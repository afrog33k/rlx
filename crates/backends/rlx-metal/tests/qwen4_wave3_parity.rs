// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parity tests for T-3213 Wave 3 Metal kernels:
//! - Native Metal GPU + ICB `llada2.group_limited_gate`
//! - Dense `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` Steel F16 GEMM (`RLX_METAL_STEEL_GEMM=1`, non-ICB and ICB)
//! - Grouped MoE `IQ4_XS`/`Q4_K` Steel F16 GEMM (`RLX_METAL_MOE_STEEL=1`, E=16 & E=256, non-ICB and ICB)
//! - `sdpa_decode_m1_partial_hd_256` (`kv_seq=1921`, `mask_kind=2` 80% masked padding)
//! - `sdpa_prefill_fa2_d256` (`BQ=16`, `seq_q=113`, `seq_k=2033`, causal & 80%-masked bias)
//! - `q4k_mv_routed_f32_sg` half-warp split (`k_dim=512` / `nb=2`) and full-warp (`k_dim=2048` / `nb=8`)

#![cfg(target_os = "macos")]

use rlx_cpu::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef, register_cpu_kernel};
use rlx_ir::op::{Activation, BinaryOp, MaskKind, ReduceOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Node, NodeId, Op, OpExtension, Shape, VjpContext, register_op};
use rlx_metal::device::metal_device;
use rlx_metal::icb;
use rlx_metal::llada2_gate::OP_NAME as GATE_OP_NAME;
use rlx_metal::op_registry::lookup_metal_gpu_kernel;
use rlx_metal::thunk::Thunk;
use rlx_runtime::{Device, Session};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock_env() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn icb_weight_tag_dummy() -> usize {
    1usize << 63
}

fn register_gate_for_test() {
    struct GateIr;
    impl OpExtension for GateIr {
        fn name(&self) -> &str {
            GATE_OP_NAME
        }
        fn num_inputs(&self) -> usize {
            2
        }
        fn infer_shape(&self, inputs: &[&Shape], attrs: &[u8]) -> Shape {
            let rows = inputs[0].dim(0).unwrap_static();
            let top_k = if attrs.len() >= 12 {
                u32::from_le_bytes(attrs[8..12].try_into().unwrap()) as usize
            } else {
                8
            };
            Shape::new(&[rows, top_k * 2], DType::F32)
        }
        fn vjp(&self, _node: &Node, _ctx: &mut VjpContext) -> Vec<(usize, NodeId)> {
            vec![]
        }
    }

    struct GateCpu;
    impl CpuKernel for GateCpu {
        fn name(&self) -> &str {
            GATE_OP_NAME
        }
        fn execute(
            &self,
            inputs: &[CpuTensorRef<'_>],
            output: CpuTensorMut<'_>,
            attrs: &[u8],
        ) -> Result<(), String> {
            let sig = inputs[0].expect_f32("sig")?;
            let route = inputs[1].expect_f32("route")?;
            let out = output.expect_f32_mut("out")?;
            rlx_cpu::llada2_gate::execute_gate_f32(sig, route, out, attrs)
        }
    }

    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        register_op(Arc::new(GateIr));
        register_cpu_kernel(Arc::new(GateCpu));
        rlx_metal::llada2_gate::register();
    });
}

fn gate_attrs(
    n_group: u32,
    topk_group: u32,
    top_k: u32,
    routed_scaling: f32,
    num_experts: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&n_group.to_le_bytes());
    out.extend_from_slice(&topk_group.to_le_bytes());
    out.extend_from_slice(&top_k.to_le_bytes());
    out.extend_from_slice(&routed_scaling.to_le_bytes());
    out.extend_from_slice(&num_experts.to_le_bytes());
    out
}

#[test]
fn llada2_group_limited_gate_gpu_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    register_gate_for_test();

    for (rows, num_experts, n_group, topk_group, top_k, scaling) in [
        (1usize, 256u32, 1u32, 1u32, 8u32, 1.0f32),
        (128usize, 256u32, 8u32, 4u32, 8u32, 2.5f32),
    ] {
        let e = num_experts as usize;
        let mut sig = vec![0.0f32; rows * e];
        let mut route = vec![0.0f32; rows * e];
        for r in 0..rows {
            for i in 0..e {
                let base = ((r * 37 + i * 13) % 97) as f32 * 0.01;
                sig[r * e + i] = base + 0.05;
                // Deliberate exact ties on even expert indices in rows % 2 == 0.
                route[r * e + i] = if r % 2 == 0 && i % 16 == 0 {
                    0.75
                } else {
                    base
                };
            }
        }
        let attrs = gate_attrs(n_group, topk_group, top_k, scaling, num_experts);

        let mut cpu_ref = vec![0.0f32; rows * top_k as usize * 2];
        rlx_cpu::llada2_gate::execute_gate_f32(&sig, &route, &mut cpu_ref, &attrs)
            .expect("cpu gate");

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut g2 = Graph::new("llada2_gate_direct");
            let s2 = g2.input("sig", Shape::new(&[rows, e], DType::F32));
            let r2 = g2.input("route", Shape::new(&[rows, e], DType::F32));
            let y = g2.add_node(
                Op::Custom {
                    name: GATE_OP_NAME.to_string(),
                    num_inputs: 2,
                    attrs: attrs.clone(),
                },
                vec![s2, r2],
                Shape::new(&[rows, top_k as usize * 2], DType::F32),
            );
            g2.set_outputs(vec![y]);

            let metal = Session::new(Device::Metal)
                .compile(g2)
                .run(&[("sig", &sig), ("route", &route)])
                .remove(0);

            for r in 0..rows {
                let row_off = r * top_k as usize * 2;
                for k_idx in 0..top_k as usize {
                    assert_eq!(
                        metal[row_off + k_idx],
                        cpu_ref[row_off + k_idx],
                        "gate index mismatch row={r} k={k_idx} icb={icb_flag}"
                    );
                    let dw = (metal[row_off + top_k as usize + k_idx]
                        - cpu_ref[row_off + top_k as usize + k_idx])
                        .abs();
                    assert!(
                        dw < 1e-6,
                        "gate weight mismatch row={r} k={k_idx} icb={icb_flag}: dw={dw}"
                    );
                }
            }
        }

        // Explicitly assert ICB records [Activation, CustomGpuOp("llada2.group_limited_gate")] into 1 segment.
        let dev = metal_device().expect("Metal device");
        let arena = dev.device.new_buffer(
            256 * 1024,
            rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
        );
        let kernel = lookup_metal_gpu_kernel(GATE_OP_NAME).expect("GPU llada2_gate kernel");
        assert!(kernel.supports_icb());
        let act = Thunk::ActivationInPlace {
            data: 0,
            len: (rows * e) as u32,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        };
        let gate_thunk = Thunk::CustomGpuOp {
            kernel,
            inputs: vec![
                (0, (rows * e) as u32, Shape::new(&[rows, e], DType::F32)),
                (
                    rows * e * 4,
                    (rows * e) as u32,
                    Shape::new(&[rows, e], DType::F32),
                ),
            ],
            output: (
                rows * e * 8,
                (rows * top_k as usize * 2) as u32,
                Shape::new(&[rows, top_k as usize * 2], DType::F32),
            ),
            attrs,
        };
        let segs = icb::compile_segments(&[act, gate_thunk], &arena, Some(&arena), &dev.device);
        assert_eq!(
            segs.len(),
            1,
            "llada2_gate must record inside 1 ICB segment"
        );
        assert_eq!(segs[0].segment.command_count, 2);
    }
}

#[test]
fn kquant_steel_f16_dense_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let k = 512usize;
    for (m, n) in [(64usize, 256usize), (129usize, 192usize)] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.45)
            .collect();
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).cos()).collect();

        for (scheme, ggml, label) in [
            (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "Q4K"),
            (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, "Q5K"),
            (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, "Q6K"),
            (QuantScheme::GgufIQ4XS, rlx_gguf::GgmlType::IQ4XS, "IQ4XS"),
        ] {
            let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut g = Graph::new("kquant_steel_dense");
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

                let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 3e-3 * (1.0 + peak);
                let max_abs = cpu
                    .iter()
                    .zip(&metal)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "kquant_steel_f16 {label} m={m} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e} tol={tol:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "kquant_steel_f16 {label} m={m} n={n} icb={icb_flag} max_abs={max_abs} > tol={tol}"
                );
            }
        }
    }

    // Confirm ICB compilation uses 1 segment when RLX_METAL_STEEL_GEMM=1.
    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );
    for scheme in [
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ5K,
        QuantScheme::GgufQ6K,
        QuantScheme::GgufIQ4XS,
    ] {
        let act = Thunk::ActivationInPlace {
            data: 0,
            len: 64 * k as u32,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        };
        let mm = Thunk::DequantMatMulGguf {
            x: 0,
            w_q: icb_weight_tag_dummy(),
            dst: 4096,
            m: 64,
            k: k as u32,
            n: 256,
            scheme,
            x_f16: false,
            dst_f16: false,
        };
        let segs = icb::compile_segments(&[act, mm], &arena, Some(&arena), &dev.device);
        assert_eq!(
            segs.len(),
            1,
            "steel {scheme:?} must compile into 1 segment"
        );
        assert_eq!(segs[0].segment.command_count, 2);
    }
}

#[test]
fn kquant_grouped_steel_f16_moe_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _moe_steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    for (experts, m, k, n) in [
        (16usize, 64usize, 512usize, 256usize),
        (256usize, 256usize, 512usize, 256usize),
    ] {
        let w_row: Vec<f32> = (0..experts * k * n)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let idx: Vec<f32> = (0..m)
            .map(|r| {
                if r + 1 == m {
                    (experts + 5) as f32
                } else {
                    ((r * 7) % experts) as f32
                }
            })
            .collect();
        let idx_cpu: Vec<f32> = idx
            .iter()
            .map(|&v| if (v as usize) >= experts { 0.0 } else { v })
            .collect();

        for (scheme, ggml, label) in [
            (QuantScheme::GgufIQ4XS, rlx_gguf::GgmlType::IQ4XS, "IQ4XS"),
            (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "Q4K"),
        ] {
            let mut packed = Vec::new();
            for e in 0..experts {
                let slab = &w_row[e * k * n..(e + 1) * k * n];
                packed.extend(rlx_gguf::quantize(slab, ggml).expect("quantize"));
            }

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut g = Graph::new("kquant_grouped_steel");
                let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
                let x_act = g.add_node(
                    Op::Activation(Activation::Silu),
                    vec![x_in],
                    Shape::new(&[m, k], DType::F32),
                );
                let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
                let e_in = g.input("e", Shape::new(&[m], DType::F32));
                let y = g.add_node(
                    Op::DequantGroupedMatMul { scheme },
                    vec![x_act, w, e_in],
                    Shape::new(&[m, n], DType::F32),
                );
                g.set_outputs(vec![y]);

                let mut c_metal = Session::new(Device::Metal).compile(g.clone());
                c_metal.set_param_typed("w", &packed, DType::U8);
                let metal = c_metal
                    .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
                    .remove(0);

                let mut c_cpu = Session::new(Device::Cpu).compile(g);
                c_cpu.set_param_typed("w", &packed, DType::U8);
                let cpu = c_cpu
                    .run(&[("x", x.as_slice()), ("e", idx_cpu.as_slice())])
                    .remove(0);

                let valid_rows = m - 1;
                let peak = cpu[..valid_rows * n]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let tol = 3e-3 * (1.0 + peak);
                let max_abs = cpu[..valid_rows * n]
                    .iter()
                    .zip(&metal[..valid_rows * n])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "grouped_steel {label} E={experts} m={m} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e} tol={tol:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "grouped_steel {label} E={experts} m={m} icb={icb_flag} max_abs={max_abs} > tol={tol}"
                );
                let tail_max = metal[(m - 1) * n..m * n]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(tail_max, 0.0, "out-of-range expert tail non-zero");
            }

            let dev = metal_device().expect("Metal device");
            let arena = dev.device.new_buffer(
                64 * 1024,
                rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
            );
            let act = Thunk::ActivationInPlace {
                data: 0,
                len: (m * k) as u32,
                act: Activation::Silu,
                dt: rlx_metal::thunk::HalfFlag::F32,
            };
            let moe = Thunk::DequantGroupedMatMulGguf {
                input: 0,
                w_q: icb_weight_tag_dummy(),
                expert_idx: 2048,
                dst: 4096,
                m: m as u32,
                k_dim: k as u32,
                n: n as u32,
                num_experts: experts as u32,
                scheme,
                scale: None,
            };
            let segs = icb::compile_segments(&[act, moe], &arena, Some(&arena), &dev.device);
            assert_eq!(segs.len(), 1);
            let expected_cmds = if m <= 64 { 3 } else { 4 };
            assert_eq!(segs[0].segment.command_count, expected_cmds);
        }
    }
}

#[test]
fn sdpa_decode_m1_partial_hd_256_mask2_padding_matches_cpu() {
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
    let (sq, sk) = (1usize, 1921usize);
    let q: Vec<f32> = (0..b * sq * heads * hd)
        .map(|i| ((i as f32) * 0.013).sin() * 0.35)
        .collect();
    let k: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.019).cos() * 0.35)
        .collect();
    let v: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.023).sin() * 0.45)
        .collect();
    // 80% masked padding (live on ~20% + always tail slot sk - 1).
    let mask: Vec<f32> = (0..sk)
        .map(|ki| {
            if ki + 1 == sk || ki % 5 == 0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let mut g = Graph::new("sdpa_decode_m1_hd256_mask2");
    let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
    let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
    let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
    let mn = g.input("m", Shape::new(&[b, sk], DType::F32));
    let out = g.add_node(
        Op::Attention {
            num_heads: heads,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: MaskKind::Custom,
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
    eprintln!("sdpa_decode_m1_partial_hd_256 kv_seq=1921 mask2 max_abs={max_abs:.6e}");
    assert!(max_abs <= 1e-4, "decode hd256 mask2 max_abs={max_abs}");
}

#[test]
fn sdpa_prefill_fa2_d256_causal_and_masked_bias_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _fa2 = rlx_ir::env::scoped("RLX_METAL_PREFILL_FA2", "1");
    let (b, heads, kv_heads, hd) = (1usize, 16usize, 2usize, 256usize);
    let (sq, sk) = (113usize, 2033usize);
    let q: Vec<f32> = (0..b * sq * heads * hd)
        .map(|i| ((i as f32) * 0.013).sin() * 0.35)
        .collect();
    let k: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.019).cos() * 0.35)
        .collect();
    let v: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.023).sin() * 0.45)
        .collect();

    // 1. Causal mask
    {
        let mut g = Graph::new("sdpa_fa2_d256_causal_2033");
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
        eprintln!("sdpa_prefill_fa2_d256 causal sq=113 sk=2033 max_abs={max_abs:.6e}");
        assert!(max_abs <= 5e-3, "fa2_d256 causal max_abs={max_abs}");
    }

    // 2. Cached bias mask with >80% all-masked 16x16 tiles.
    {
        let mut mask = vec![-1e9f32; b * heads * sq * sk];
        for hi in 0..heads {
            for qi in 0..sq {
                // Only keys inside [1600 .. 1984) are live; ~81% of K-tiles are completely masked!
                for ki in 1600..=(1680 + (qi * 2)).min(sk - 1) {
                    mask[(hi * sq + qi) * sk + ki] = 0.0;
                }
            }
        }
        let mut g = Graph::new("sdpa_fa2_d256_bias_2033");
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
        eprintln!("sdpa_prefill_fa2_d256 bias sq=113 sk=2033 max_abs={max_abs:.6e}");
        assert!(max_abs <= 5e-3, "fa2_d256 bias max_abs={max_abs}");
    }
}

#[test]
fn q4k_mv_routed_nb2_and_nb8_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "0");
    let experts = 16usize;
    let m = 4usize;
    let n = 256usize;
    for k in [512usize, 2048usize] {
        let w_row: Vec<f32> = (0..experts * k * n)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let mut packed = Vec::new();
        for e in 0..experts {
            let slab = &w_row[e * k * n..(e + 1) * k * n];
            packed.extend(rlx_gguf::quantize(slab, rlx_gguf::GgmlType::Q4K).expect("quantize q4k"));
        }
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).cos()).collect();
        let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % experts) as f32).collect();

        let mut g = Graph::new("q4k_mv_routed_nb_check");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let e_in = g.input("e", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_in, w, e_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_metal = Session::new(Device::Metal).compile(g.clone());
        c_metal.set_param_typed("w", &packed, DType::U8);
        let metal = c_metal
            .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
            .remove(0);

        let mut c_cpu = Session::new(Device::Cpu).compile(g);
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu
            .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
            .remove(0);

        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("q4k_mv_routed k={k}: max_abs={max_abs:.6e}");
        assert!(max_abs <= 1e-4, "q4k_mv_routed k={k} max_abs={max_abs}");
    }
}

#[test]
fn q8_0_col32_non32_and_sk_match_cpu() {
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
    let _col = rlx_ir::env::scoped("RLX_Q8_COL", "1");
    let _intra = rlx_ir::env::scoped("RLX_Q8_COL_INTRA", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    for (k, n) in [(8192usize, 260usize), (2048usize, 64usize)] {
        assert!(icb::q8_sk_count(1, k as u32, n as u32, QuantScheme::GgufQ8_0) > 1);
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).cos()).collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8");

        let mut g = Graph::new("q8_col32_sk");
        let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![x_in],
            Shape::new(&[1, k], DType::F32),
        );
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x_act, w],
            Shape::new(&[1, n], DType::F32),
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
        eprintln!("q8_col32_sk m=1 k={k} n={n}: max_abs={max_abs:.6e}");
        assert!(max_abs <= 1e-4, "q8_col32_sk k={k} n={n} max_abs={max_abs}");
    }
}

#[test]
fn q8_0_steel_sk_prefill_matches_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _steel_sk = rlx_ir::env::scoped("RLX_METAL_Q8_STEEL_SK", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let (m, k, n) = (512usize, 8192usize, 260usize);
    assert!(icb::q8_sk_count(m as u32, k as u32, n as u32, QuantScheme::GgufQ8_0) > 1);
    let w_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.009).sin() * 0.35)
        .collect();
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).cos()).collect();
    let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8");

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut g = Graph::new("q8_steel_sk_prefill");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![x_in],
            Shape::new(&[m, k], DType::F32),
        );
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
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

        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 3e-3 * (1.0 + peak);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "q8_steel_sk m={m} k={k} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e} tol={tol:.6e}"
        );
        assert!(
            max_abs <= tol,
            "q8_steel_sk icb={icb_flag} max_abs={max_abs} > tol={tol}"
        );
    }
}

#[test]
fn iq4_xs_mv_routed_nr1_and_q5k_mv_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    {
        let (experts, m, k, n) = (256usize, 8usize, 2048usize, 512usize);
        let base_slab: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.011).sin() * 0.4)
            .collect();
        let base_packed =
            rlx_gguf::quantize(&base_slab, rlx_gguf::GgmlType::IQ4XS).expect("quantize iq4xs");
        let slab_bytes = base_packed.len();
        let mut packed = Vec::with_capacity(experts * slab_bytes);
        for _ in 0..experts {
            packed.extend_from_slice(&base_packed);
        }
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).cos()).collect();
        let idx: Vec<f32> = (0..m).map(|r| ((r * 29 + 3) % experts) as f32).collect();

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut g = Graph::new("iq4_xs_mv_routed_nr1");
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
                    scheme: QuantScheme::GgufIQ4XS,
                },
                vec![x_act, w, e_in],
                Shape::new(&[m, n], DType::F32),
            );
            g.set_outputs(vec![y]);

            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w", &packed, DType::U8);
            let metal = c_metal
                .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
                .remove(0);

            let mut c_cpu = Session::new(Device::Cpu).compile(g);
            c_cpu.set_param_typed("w", &packed, DType::U8);
            let cpu = c_cpu
                .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
                .remove(0);

            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("iq4_xs_mv_routed nr1 icb={icb_flag}: max_abs={max_abs:.6e}");
            assert!(
                max_abs <= 1e-4,
                "iq4_xs_mv_routed nr1 icb={icb_flag} max_abs={max_abs}"
            );
        }
    }

    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let (k, n) = (2048usize, 4096usize);
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.019).cos()).collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q5K).expect("quantize q5k");

        let mut g = Graph::new("q5k_mv_vec");
        let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![x_in],
            Shape::new(&[1, k], DType::F32),
        );
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ5K,
            },
            vec![x_act, w],
            Shape::new(&[1, n], DType::F32),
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
        eprintln!("q5k_mv m=1 k={k} n={n}: max_abs={max_abs:.6e}");
        assert!(max_abs <= 1e-4, "q5k_mv max_abs={max_abs}");
    }
}

#[test]
fn hc_combine_rms_norm_mix_matches_two_reshapes_and_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (hc, d, n0, n1) = (4usize, 2048usize, 256usize, 4usize);
    let width = hc * d;

    let res: Vec<f32> = (0..width)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let y: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.019).cos() * 0.4).collect();
    let inj_raw: Vec<f32> = (0..hc).map(|i| -0.6 + (i as f32) * 0.4).collect();
    let gamma: Vec<f32> = (0..width).map(|i| 0.8 + ((i % 37) as f32) * 0.01).collect();
    let w0_row: Vec<f32> = (0..n0 * width)
        .map(|i| ((i as f32) * 0.007).sin() * 0.2)
        .collect();
    let w1_row: Vec<f32> = (0..n1 * width)
        .map(|i| ((i as f32) * 0.011).cos() * 0.2)
        .collect();
    let w0_packed = rlx_gguf::quantize(&w0_row, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
    let w1_packed = rlx_gguf::quantize(&w1_row, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");

    for with_inject in [true, false] {
        let mut g = Graph::new("hc_combine_two_reshapes");
        let res_in = g.input("res", Shape::new(&[1, 1, hc, d], DType::F32));
        let y_in = g.input("y", Shape::new(&[1, 1, d], DType::F32));
        let inj_in = g.input("inj", Shape::new(&[1, hc], DType::F32));
        let ones = g.param("ones", Shape::new(&[d], DType::F32));
        let zb = g.param("zb", Shape::new(&[d], DType::F32));
        let gamma_p = g.param("gamma", Shape::new(&[width], DType::F32));
        let w0_p = g.param("w0", Shape::new(&[w0_packed.len()], DType::U8));
        let w1_p = if with_inject {
            Some(g.param("w1", Shape::new(&[w1_packed.len()], DType::U8)))
        } else {
            None
        };

        let inv_hc = g.add_node(
            Op::Constant {
                data: 0.25f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let two = g.add_node(
            Op::Constant {
                data: 2.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let scaled_inj = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_in, inv_hc],
            Shape::new(&[1, hc], DType::F32),
        );
        let sig_inj = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![scaled_inj],
            Shape::new(&[1, hc], DType::F32),
        );
        let inj_2sig = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![sig_inj, two],
            Shape::new(&[1, hc], DType::F32),
        );
        let w_s = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 1, hc as i64, 1],
            },
            vec![inj_2sig],
            Shape::new(&[1, 1, hc, 1], DType::F32),
        );
        let y_s = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 1, 1, d as i64],
            },
            vec![y_in],
            Shape::new(&[1, 1, 1, d], DType::F32),
        );
        let placed = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![y_s, w_s],
            Shape::new(&[1, 1, hc, d], DType::F32),
        );
        let combine_out = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![res_in, placed],
            Shape::new(&[1, 1, hc, d], DType::F32),
        );
        // Double reshape: [1, 1, 4, 2048] -> [1, 8192] -> [1, 4, 2048] (exact hc.rs + common.rs IR)
        let flat1 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, width as i64],
            },
            vec![combine_out],
            Shape::new(&[1, width], DType::F32),
        );
        let flat2 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, hc as i64, d as i64],
            },
            vec![flat1],
            Shape::new(&[1, hc, d], DType::F32),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat2, ones, zb],
            Shape::new(&[1, hc, d], DType::F32),
        );
        let g_r = g.add_node(
            Op::Reshape {
                new_shape: vec![hc as i64, d as i64],
            },
            vec![gamma_p],
            Shape::new(&[hc, d], DType::F32),
        );
        let scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, g_r],
            Shape::new(&[1, hc, d], DType::F32),
        );
        let norm_out = g.add_node(
            Op::Reshape {
                new_shape: vec![1, width as i64],
            },
            vec![scaled],
            Shape::new(&[1, width], DType::F32),
        );
        // Emit w1 BEFORE w0 so swap-to-out0 is also exercised.
        let mut outs = Vec::new();
        let o1_opt = w1_p.map(|p| {
            g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![norm_out, p],
                Shape::new(&[1, n1], DType::F32),
            )
        });
        let lo_raw = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0_p],
            Shape::new(&[1, n0], DType::F32),
        );
        let lo_scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![lo_raw, inv_hc],
            Shape::new(&[1, n0], DType::F32),
        );
        let out0 = g.add_node(
            Op::Activation(Activation::Silu),
            vec![lo_scaled],
            Shape::new(&[1, n0], DType::F32),
        );
        outs.push(combine_out);
        outs.push(norm_out);
        outs.push(out0);
        if let Some(o1) = o1_opt {
            outs.push(o1);
        }
        g.set_outputs(outs);

        let matches = rlx_metal::qwen4_prep::pure_ir_match_hc_combine_rms_norm_mix(&g);
        assert_eq!(
            matches.len(),
            1,
            "expected 1 match (with_inject={with_inject})"
        );

        let ones_v = vec![1.0f32; d];
        let zb_v = vec![0.0f32; d];
        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("ones", &ones_v);
        c_cpu.set_param("zb", &zb_v);
        c_cpu.set_param("gamma", &gamma);
        c_cpu.set_param_typed("w0", &w0_packed, DType::U8);
        if with_inject {
            c_cpu.set_param_typed("w1", &w1_packed, DType::U8);
        }
        let cpu = c_cpu.run(&[
            ("res", res.as_slice()),
            ("y", y.as_slice()),
            ("inj", inj_raw.as_slice()),
        ]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param("ones", &ones_v);
            c_metal.set_param("zb", &zb_v);
            c_metal.set_param("gamma", &gamma);
            c_metal.set_param_typed("w0", &w0_packed, DType::U8);
            if with_inject {
                c_metal.set_param_typed("w1", &w1_packed, DType::U8);
            }
            let metal = c_metal.run(&[
                ("res", res.as_slice()),
                ("y", y.as_slice()),
                ("inj", inj_raw.as_slice()),
            ]);
            assert_eq!(cpu.len(), metal.len());
            for (idx, (cv, mv)) in cpu.iter().zip(&metal).enumerate() {
                let max_abs = cv
                    .iter()
                    .zip(mv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "hc_combine with_inject={with_inject} icb={icb_flag} out[{idx}]: max_abs={max_abs:.6e}"
                );
                let tol = if idx < 2 { 1e-4 } else { 5e-3 };
                assert!(
                    max_abs <= tol,
                    "hc_combine with_inject={with_inject} icb={icb_flag} out[{idx}] max_abs={max_abs} > {tol}"
                );
            }
        }
    }
}

#[test]
fn sgemm_small_n_257_matches_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (m, k, n) = (1usize, 2048usize, 257usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).cos()).collect();
    let w: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.3)
        .collect();

    let mut g = Graph::new("sgemm_n257");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let x_act = g.add_node(
        Op::Activation(Activation::Silu),
        vec![x_in],
        Shape::new(&[m, k], DType::F32),
    );
    let w_p = g.param("w", Shape::new(&[k, n], DType::F32));
    let y = g.add_node(
        Op::MatMul,
        vec![x_act, w_p],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param("w", &w);
    let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_metal = Session::new(Device::Metal).compile(g.clone());
        c_metal.set_param("w", &w);
        let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("sgemm m=1 k=2048 n=257 icb={icb_flag}: max_abs={max_abs:.6e}");
        assert!(
            max_abs <= 1e-4,
            "sgemm n=257 icb={icb_flag} max_abs={max_abs}"
        );
    }
}

#[test]
fn q8_0_steel_sk_concurrent_siblings_no_scratch_race() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _steel_sk = rlx_ir::env::scoped("RLX_METAL_Q8_STEEL_SK", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let (m, k, n1, n2) = (16usize, 8192usize, 256usize, 4usize);
    assert!(icb::q8_sk_count(m as u32, k as u32, n1 as u32, QuantScheme::GgufQ8_0) > 1);
    assert!(icb::q8_sk_count(m as u32, k as u32, n2 as u32, QuantScheme::GgufQ8_0) > 1);

    let w1_row: Vec<f32> = (0..n1 * k)
        .map(|i| ((i as f32) * 0.007).sin() * 0.35)
        .collect();
    let w2_row: Vec<f32> = (0..n2 * k)
        .map(|i| ((i as f32) * 0.019).cos() * 0.40)
        .collect();
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).cos() * 0.8)
        .collect();
    let p1 = rlx_gguf::quantize(&w1_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 n1");
    let p2 = rlx_gguf::quantize(&w2_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 n2");

    let mut g_cpu = Graph::new("q8_steel_sk_siblings_cpu");
    let xc = g_cpu.input("x", Shape::new(&[m, k], DType::F32));
    let xac = g_cpu.add_node(
        Op::Activation(Activation::Silu),
        vec![xc],
        Shape::new(&[m, k], DType::F32),
    );
    let w1c = g_cpu.param("w1", Shape::new(&[p1.len()], DType::U8));
    let w2c = g_cpu.param("w2", Shape::new(&[p2.len()], DType::U8));
    let y1c = g_cpu.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![xac, w1c],
        Shape::new(&[m, n1], DType::F32),
    );
    let y2c = g_cpu.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![xac, w2c],
        Shape::new(&[m, n2], DType::F32),
    );
    g_cpu.set_outputs(vec![y1c, y2c]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g_cpu.clone());
    c_cpu.set_param_typed("w1", &p1, DType::U8);
    c_cpu.set_param_typed("w2", &p2, DType::U8);
    let cpu_outs = c_cpu.run(&[("x", x.as_slice())]);
    let cpu1 = &cpu_outs[0];
    let cpu2 = &cpu_outs[1];
    let tol1 = 3e-3 * (1.0 + cpu1.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
    let tol2 = 3e-3 * (1.0 + cpu2.iter().map(|v| v.abs()).fold(0.0f32, f32::max));

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_metal = Session::new(Device::Metal).compile(g_cpu.clone());
        c_metal.set_param_typed("w1", &p1, DType::U8);
        c_metal.set_param_typed("w2", &p2, DType::U8);
        for iter in 0..10 {
            let metal_outs = c_metal.run(&[("x", x.as_slice())]);
            let d1 = cpu1
                .iter()
                .zip(&metal_outs[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d2 = cpu2
                .iter()
                .zip(&metal_outs[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d1 <= tol1 && d2 <= tol2,
                "q8_steel_sk sibling race icb={icb_flag} iter={iter}: d1={d1} (tol {tol1}), d2={d2} (tol {tol2})"
            );
        }
    }
}

#[test]
fn gated_delta_net_save_checkpoints_matches_cpu_direct_and_icb() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (b, s, h, n) = (1usize, 8usize, 4usize, 128usize);
    let out_elems = b * s * h * n;
    let ckpt_elems = out_elems * n;
    let state_elems = b * h * n * n;

    let q: Vec<f32> = (0..out_elems)
        .map(|i| ((i as f32) * 0.017).sin() * 0.25)
        .collect();
    let k: Vec<f32> = (0..out_elems)
        .map(|i| ((i as f32) * 0.023).cos() * 0.25)
        .collect();
    let v: Vec<f32> = (0..out_elems)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let g: Vec<f32> = (0..b * s * h)
        .map(|i| -0.05 - ((i % 21) as f32) * 0.01)
        .collect();
    let beta: Vec<f32> = (0..b * s * h)
        .map(|i| 0.1 + ((i % 9) as f32) * 0.05)
        .collect();
    let state: Vec<f32> = (0..state_elems)
        .map(|i| ((i as f32) * 0.007).sin() * 0.15)
        .collect();

    let mut g_ir = Graph::new("gdn_save_checkpoints");
    let q_in = g_ir.input("q", Shape::new(&[b, s, h, n], DType::F32));
    let k_in = g_ir.input("k", Shape::new(&[b, s, h, n], DType::F32));
    let v_in = g_ir.input("v", Shape::new(&[b, s, h, n], DType::F32));
    let g_in = g_ir.input("g", Shape::new(&[b, s, h], DType::F32));
    let beta_in = g_ir.input("beta", Shape::new(&[b, s, h], DType::F32));
    let st_in = g_ir.input("state", Shape::new(&[b, h, n, n], DType::F32));
    let y = g_ir.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state: true,
            gate_per_channel: false,
        },
        vec![q_in, k_in, v_in, g_in, beta_in, st_in],
        Shape::new(&[out_elems + ckpt_elems], DType::F32),
    );
    g_ir.set_outputs(vec![y]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g_ir.clone());
    let cpu = c_cpu
        .run(&[
            ("q", q.as_slice()),
            ("k", k.as_slice()),
            ("v", v.as_slice()),
            ("g", g.as_slice()),
            ("beta", beta.as_slice()),
            ("state", state.as_slice()),
        ])
        .remove(0);
    assert_eq!(cpu.len(), out_elems + ckpt_elems);

    for (icb_flag, sg_disable) in [("0", "0"), ("1", "0"), ("0", "1")] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let _sg = rlx_ir::env::scoped("RLX_METAL_GDN_SG_DISABLE", sg_disable);
        let mut c_metal = Session::new(Device::Metal).compile(g_ir.clone());
        let metal = c_metal
            .run(&[
                ("q", q.as_slice()),
                ("k", k.as_slice()),
                ("v", v.as_slice()),
                ("g", g.as_slice()),
                ("beta", beta.as_slice()),
                ("state", state.as_slice()),
            ])
            .remove(0);
        assert_eq!(metal.len(), cpu.len());
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let ckpt = &metal[out_elems..];
        let ckpt_nonzero = ckpt.iter().any(|&val| val.abs() > 1e-3);
        let step_stride = h * n * n;
        let step0_vs_7 = ckpt[..step_stride]
            .iter()
            .zip(&ckpt[7 * step_stride..8 * step_stride])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "gdn_save_ckpt icb={icb_flag} sg_disable={sg_disable}: max_abs={max_abs:.6e} step0_vs_7={step0_vs_7:.6e}"
        );
        assert!(
            max_abs <= 1e-4,
            "gdn_save_ckpt icb={icb_flag} sg_disable={sg_disable}: max_abs={max_abs}"
        );
        assert!(ckpt_nonzero, "gdn_save_ckpt checkpoints unexpectedly zero");
        assert!(
            step0_vs_7 > 1e-3,
            "gdn_save_ckpt step 0 and step 7 unexpectedly identical: {step0_vs_7}"
        );
    }
}

#[test]
fn verify_tile8_dense_kquant_and_iq4xs_direct_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );

    let k4_cases = [
        (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "Q4K"),
        (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, "Q5K"),
        (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, "Q6K"),
        (QuantScheme::GgufIQ4XS, rlx_gguf::GgmlType::IQ4XS, "IQ4XS"),
    ];

    for (m, k, n) in [
        (8usize, 512usize, 256usize),
        (8usize, 512usize, 259usize),
        (3usize, 256usize, 131usize),
    ] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.35)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).cos() * 0.8)
            .collect();
        for &(scheme, ggml, label) in &k4_cases {
            let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
            let mut g = Graph::new("verify_tile8_k4");
            let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
            let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
            let y = g.add_node(
                Op::DequantMatMul { scheme },
                vec![x_in, w],
                Shape::new(&[m, n], DType::F32),
            );
            g.set_outputs(vec![y]);

            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param_typed("w", &packed, DType::U8);
            let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut c_metal = Session::new(Device::Metal).compile(g.clone());
                c_metal.set_param_typed("w", &packed, DType::U8);
                let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);
                let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 3e-3 * (1.0 + peak);
                let max_abs = cpu
                    .iter()
                    .zip(&metal)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "verify_tile8_k4 {label} m={m} k={k} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "verify_tile8_k4 {label} m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
                );
            }

            let act = Thunk::ActivationInPlace {
                data: 0,
                len: (m * k) as u32,
                act: Activation::Silu,
                dt: rlx_metal::thunk::HalfFlag::F32,
            };
            let mm = Thunk::DequantMatMulGguf {
                x: 0,
                w_q: icb_weight_tag_dummy(),
                dst: 16384,
                m: m as u32,
                k: k as u32,
                n: n as u32,
                scheme,
                x_f16: false,
                dst_f16: false,
            };
            let segs = icb::compile_segments(&[act, mm], &arena, Some(&arena), &dev.device);
            assert_eq!(
                segs.len(),
                1,
                "verify_tile8 {label} m={m} must compile to 1 ICB seg"
            );
            assert_eq!(segs[0].segment.command_count, 2);
        }
    }

    // Wide-N (>= 16384) VerifyTile8 path (`q6k_mm_f16_m8`, lm_head shape + odd-n tail).
    for (m, k, n) in [
        (8usize, 256usize, 16400usize),
        (5usize, 256usize, 16385usize),
    ] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i % 997) as f32) * 0.013).sin() * 0.3)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.7)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q6K).expect("quantize Q6K");
        let mut g = Graph::new("verify_tile8_m8_wide");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ6K,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w", &packed, DType::U8);
            let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);
            let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 3e-3 * (1.0 + peak);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "verify_tile8_m8 Q6K m={m} k={k} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "verify_tile8_m8 Q6K m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
    }
}

#[test]
fn verify_tile8_routed_iq4xs_and_q4k_moe_m64_direct_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _moe_steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
    let _moe_small = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "1");
    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );

    let experts = 256usize;
    let m = 64usize;
    // Deliberate hit distribution: expert 3 -> 10 hits (>8 tile split), expert 11 -> 8 hits,
    // expert 29 -> 4 hits, expert 77 -> 2 hits, remaining unique experts -> 1 hit, row 63 -> junk.
    let mut idx = Vec::with_capacity(m);
    idx.extend(std::iter::repeat_n(3.0f32, 10));
    idx.extend(std::iter::repeat_n(11.0f32, 8));
    idx.extend(std::iter::repeat_n(29.0f32, 4));
    idx.extend(std::iter::repeat_n(77.0f32, 2));
    for r in 24..63 {
        idx.push(((r * 5 + 1) % experts) as f32);
    }
    idx.push((experts + 5) as f32);
    assert_eq!(idx.len(), m);
    let idx_cpu: Vec<f32> = idx
        .iter()
        .map(|&v| if (v as usize) >= experts { 0.0 } else { v })
        .collect();

    for (k, n) in [(512usize, 256usize), (256usize, 515usize)] {
        let w_row: Vec<f32> = (0..experts * k * n)
            .map(|i| (((i % 1031) as f32) * 0.011).sin() * 0.35)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.9)
            .collect();

        for (scheme, ggml, label) in [
            (QuantScheme::GgufIQ4XS, rlx_gguf::GgmlType::IQ4XS, "IQ4XS"),
            (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "Q4K"),
        ] {
            let mut packed = Vec::new();
            for e in 0..experts {
                let slab = &w_row[e * k * n..(e + 1) * k * n];
                packed.extend(rlx_gguf::quantize(slab, ggml).expect("quantize"));
            }

            let mut g = Graph::new("verify_tile8_moe_m64");
            let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
            let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
            let e_in = g.input("e", Shape::new(&[m], DType::F32));
            let y = g.add_node(
                Op::DequantGroupedMatMul { scheme },
                vec![x_in, w, e_in],
                Shape::new(&[m, n], DType::F32),
            );
            g.set_outputs(vec![y]);

            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param_typed("w", &packed, DType::U8);
            let cpu = c_cpu
                .run(&[("x", x.as_slice()), ("e", idx_cpu.as_slice())])
                .remove(0);

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut c_metal = Session::new(Device::Metal).compile(g.clone());
                c_metal.set_param_typed("w", &packed, DType::U8);
                let metal = c_metal
                    .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
                    .remove(0);

                let valid_rows = m - 1;
                let peak = cpu[..valid_rows * n]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let tol = 3e-3 * (1.0 + peak);
                let max_abs = cpu[..valid_rows * n]
                    .iter()
                    .zip(&metal[..valid_rows * n])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "verify_tile8_moe {label} E={experts} m={m} k={k} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "verify_tile8_moe {label} m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
                );
                let tail_max = metal[(m - 1) * n..m * n]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(tail_max, 0.0, "out-of-range expert tail non-zero");
            }

            let act = Thunk::ActivationInPlace {
                data: 0,
                len: (m * k) as u32,
                act: Activation::Silu,
                dt: rlx_metal::thunk::HalfFlag::F32,
            };
            let moe = Thunk::DequantGroupedMatMulGguf {
                input: 0,
                w_q: icb_weight_tag_dummy(),
                expert_idx: 2048,
                dst: 4096,
                m: m as u32,
                k_dim: k as u32,
                n: n as u32,
                num_experts: experts as u32,
                scheme,
                scale: None,
            };
            let segs = icb::compile_segments(
                &[act.clone(), moe.clone()],
                &arena,
                Some(&arena),
                &dev.device,
            );
            assert_eq!(segs.len(), 1);
            assert_eq!(
                segs[0].segment.command_count, 3,
                "small grouped m=64 uses 1+2 cmds"
            );

            let _off = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "0");
            let segs_off = icb::compile_segments(&[act, moe], &arena, Some(&arena), &dev.device);
            assert_eq!(segs_off.len(), 1);
            assert_eq!(
                segs_off[0].segment.command_count, 4,
                "fallback grouped steel uses 1+3 cmds"
            );
        }
    }
}

#[test]
fn sdpa_verify_m8_d256_parity_direct_and_icb() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (b, sk, hd) = (1usize, 1536usize, 256usize);
    let cases = [
        ("causal_m8_gqa8", 8usize, 16usize, 2usize, MaskKind::Causal),
        ("pad_m5_gqa8", 5usize, 16usize, 2usize, MaskKind::Custom),
        (
            "causal_m2_gqa3_odd",
            2usize,
            6usize,
            2usize,
            MaskKind::Causal,
        ),
        ("bias_m8_gqa8", 8usize, 16usize, 2usize, MaskKind::Bias),
    ];

    for (label, sq, heads, kv_heads, mask_kind) in cases {
        let q: Vec<f32> = (0..b * sq * heads * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let k: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.023).cos() * 0.35)
            .collect();
        let v: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.029).sin() * 0.45)
            .collect();

        let mut g = Graph::new(&format!("verify_m8_{label}"));
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], DType::F32));

        let mask_data: Vec<f32>;
        let inputs = match mask_kind {
            MaskKind::Custom => {
                mask_data = (0..b * sk)
                    .map(|ki| {
                        if ki + 1 == sk || ki % 5 == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let mn = g.input("m", Shape::new(&[b, sk], DType::F32));
                vec![qn, kn, vn, mn]
            }
            MaskKind::Bias => {
                // ~80% masked tiles + head 0 row sq-1 completely masked to verify 0.0 with no NaN/Inf.
                let mut m = vec![-1e9f32; b * heads * sq * sk];
                for hi in 0..heads {
                    for qi in 0..sq {
                        if hi == 0 && qi + 1 == sq {
                            continue;
                        }
                        for ki in 1200..=(1340 + qi * 16).min(sk - 1) {
                            m[(hi * sq + qi) * sk + ki] = 0.0;
                        }
                    }
                }
                mask_data = m;
                let mn = g.input("m", Shape::new(&[b, heads, sq, sk], DType::F32));
                vec![qn, kn, vn, mn]
            }
            _ => {
                mask_data = Vec::new();
                vec![qn, kn, vn]
            }
        };

        let out = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind,
                score_scale: None,
                attn_logit_softcap: None,
            },
            inputs,
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![out]);

        let cpu = match mask_kind {
            MaskKind::Custom | MaskKind::Bias => Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                .remove(0),
            _ => Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v)])
                .remove(0),
        };
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 3e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let metal = match mask_kind {
                MaskKind::Custom | MaskKind::Bias => Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                    .remove(0),
                _ => Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v)])
                    .remove(0),
            };
            assert!(
                metal.iter().all(|v| v.is_finite()),
                "sdpa_verify_m8 {label} icb={icb_flag}: non-finite output"
            );
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "sdpa_verify_m8 {label} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "sdpa_verify_m8 {label} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
    }

    // Check back-to-back Attention thunks inside ICB do not race on sdpa_verify_scratch
    // and check icb::compile_segments fuses [ActivationInPlace, Attention] -> 1 segment (1 + 2 cmds).
    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let (sq, heads, kv_heads) = (8usize, 16usize, 2usize);
        let q1: Vec<f32> = (0..sq * heads * hd)
            .map(|i| ((i as f32) * 0.011).sin() * 0.3)
            .collect();
        let k1: Vec<f32> = (0..sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.013).cos() * 0.3)
            .collect();
        let v1: Vec<f32> = (0..sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect();
        let k2: Vec<f32> = (0..sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();
        let v2: Vec<f32> = (0..sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();

        let mut g = Graph::new("verify_m8_two_attn_icb");
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let k1n = g.input("k1", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let v1n = g.input("v1", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let k2n = g.input("k2", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let v2n = g.input("v2", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let o1 = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Causal,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, k1n, v1n],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        let o2 = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Causal,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![o1, k2n, v2n],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![o2]);

        let cpu = Session::new(Device::Cpu)
            .compile(g.clone())
            .run(&[
                ("q", &q1),
                ("k1", &k1),
                ("v1", &v1),
                ("k2", &k2),
                ("v2", &v2),
            ])
            .remove(0);
        let metal = Session::new(Device::Metal)
            .compile(g)
            .run(&[
                ("q", &q1),
                ("k1", &k1),
                ("v1", &v1),
                ("k2", &k2),
                ("v2", &v2),
            ])
            .remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= tol, "two-attn ICB max_abs={max_abs} > tol={tol}");

        let dev = metal_device().expect("metal device");
        let arena = dev.device.new_buffer(
            16 * 1024 * 1024,
            rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
        );
        let act = Thunk::ActivationInPlace {
            data: 0,
            len: 4096,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        };
        let attn = Thunk::Attention {
            q: 0,
            k: 131_072,
            v: 4_194_304,
            mask: 0,
            out: 8_388_608,
            batch: 1,
            seq: 8,
            kv_seq: 1536,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            v_head_dim: 256,
            mask_kind: 1,
            window: 0,
            dt: rlx_metal::thunk::HalfFlag::F32,
            kv_f16: false,
            bhsd: 0,
            score_scale: 0.0,
            attn_logit_softcap: 0.0,
        };
        let segs = icb::compile_segments(&[act, attn], &arena, Some(&arena), &dev.device);
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0].segment.command_count, 3,
            "[Silu, Attention] uses 1+2 ICB cmds"
        );
    }
}

#[test]
fn q8_sk_concurrent_siblings_m8_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _q8_sk = rlx_ir::env::scoped("RLX_Q8_SK", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let (m, k, n) = (8usize, 2048usize, 512usize);
    assert!(icb::q8_sk_count(m as u32, k as u32, n as u32, QuantScheme::GgufQ8_0) > 1);

    let w1_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.007).sin() * 0.35)
        .collect();
    let w2_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.019).cos() * 0.40)
        .collect();
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).cos() * 0.8)
        .collect();
    let p1 = rlx_gguf::quantize(&w1_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 w1");
    let p2 = rlx_gguf::quantize(&w2_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 w2");

    let mut g = Graph::new("q8_sk_m8_siblings");
    let xn = g.input("x", Shape::new(&[m, k], DType::F32));
    let x_act = g.add_node(
        Op::Activation(Activation::Silu),
        vec![xn],
        Shape::new(&[m, k], DType::F32),
    );
    let w1 = g.param("w1", Shape::new(&[p1.len()], DType::U8));
    let w2 = g.param("w2", Shape::new(&[p2.len()], DType::U8));
    let y1 = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_act, w1],
        Shape::new(&[m, n], DType::F32),
    );
    let y2 = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_act, w2],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y1, y2]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param_typed("w1", &p1, DType::U8);
    c_cpu.set_param_typed("w2", &p2, DType::U8);
    let cpu_outs = c_cpu.run(&[("x", x.as_slice())]);
    let tol1 = 5e-3 * (1.0 + cpu_outs[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max));
    let tol2 = 5e-3 * (1.0 + cpu_outs[1].iter().map(|v| v.abs()).fold(0.0f32, f32::max));

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_metal = Session::new(Device::Metal).compile(g.clone());
        c_metal.set_param_typed("w1", &p1, DType::U8);
        c_metal.set_param_typed("w2", &p2, DType::U8);
        for iter in 0..10 {
            let metal_outs = c_metal.run(&[("x", x.as_slice())]);
            let d1 = cpu_outs[0]
                .iter()
                .zip(&metal_outs[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d2 = cpu_outs[1]
                .iter()
                .zip(&metal_outs[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d1 <= tol1 && d2 <= tol2,
                "q8_sk_m8 sibling race icb={icb_flag} iter={iter}: d1={d1} (tol {tol1}), d2={d2} (tol {tol2})"
            );
        }
    }

    // Regression: 4-sibling (split-K multi) and 5-sibling (overflows cb_off+216 -> falls back cleanly)
    // Q8_0 multi runs under RLX_Q8_MULTI=1 + RLX_Q8_SK=1 + RLX_USE_ICB=1.
    let _multi = rlx_ir::env::scoped("RLX_Q8_MULTI", "1");
    let _icb1 = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    for n_sibs in [4usize, 5usize] {
        let n_s = 256usize;
        let mut params: Vec<Vec<u8>> = Vec::with_capacity(n_sibs);
        let mut g5 = Graph::new(&format!("q8_multi_sk_m8_x{n_sibs}"));
        let xn5 = g5.input("x", Shape::new(&[m, k], DType::F32));
        let x_act5 = g5.add_node(
            Op::Activation(Activation::Silu),
            vec![xn5],
            Shape::new(&[m, k], DType::F32),
        );
        let mut outs5 = Vec::with_capacity(n_sibs);
        for si in 0..n_sibs {
            let w_row: Vec<f32> = (0..n_s * k)
                .map(|i| ((i as f32 + si as f32 * 13.0) * 0.011).sin() * 0.35)
                .collect();
            let p = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize multi");
            let wn = g5.param(&format!("w{si}"), Shape::new(&[p.len()], DType::U8));
            params.push(p);
            outs5.push(g5.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![x_act5, wn],
                Shape::new(&[m, n_s], DType::F32),
            ));
        }
        g5.set_outputs(outs5);

        let mut c_cpu5 = Session::new(Device::Cpu).compile(g5.clone());
        let mut c_met5 = Session::new(Device::Metal).compile(g5);
        for (si, p) in params.iter().enumerate() {
            let name = format!("w{si}");
            c_cpu5.set_param_typed(&name, p, DType::U8);
            c_met5.set_param_typed(&name, p, DType::U8);
        }
        let cpu5 = c_cpu5.run(&[("x", x.as_slice())]);
        let met5 = c_met5.run(&[("x", x.as_slice())]);
        for si in 0..n_sibs {
            let peak = cpu5[si].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 5e-3 * (1.0 + peak);
            let diff = cpu5[si]
                .iter()
                .zip(&met5[si])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff <= tol,
                "q8_multi_sk n_sibs={n_sibs} sibling={si}: diff={diff} > tol={tol}"
            );
        }
    }

    // Swallowed-barrier RAW race regression: [T0(Q8_0), T1(Q8_0), T2(Silu consuming T0.dst)]
    // at both m=1 (q8_col_sk > 1) and m=8 (RLX_Q8_SK=1) across 10 iterations under ICB.
    for m_chain in [1usize, 8usize] {
        let (k_c, n_c) = (2048usize, 512usize);
        let xc: Vec<f32> = (0..m_chain * k_c)
            .map(|i| ((i as f32) * 0.017).cos() * 0.7)
            .collect();
        let w0c: Vec<f32> = (0..n_c * k_c)
            .map(|i| ((i as f32) * 0.009).sin() * 0.35)
            .collect();
        let w1c: Vec<f32> = (0..n_c * k_c)
            .map(|i| ((i as f32) * 0.015).cos() * 0.35)
            .collect();
        let p0c = rlx_gguf::quantize(&w0c, rlx_gguf::GgmlType::Q8_0).expect("quantize chain w0");
        let p1c = rlx_gguf::quantize(&w1c, rlx_gguf::GgmlType::Q8_0).expect("quantize chain w1");

        let mut gc = Graph::new(&format!("q8_multi_chain_m{m_chain}"));
        let xnc = gc.input("x", Shape::new(&[m_chain, k_c], DType::F32));
        let xac = gc.add_node(
            Op::Activation(Activation::Silu),
            vec![xnc],
            Shape::new(&[m_chain, k_c], DType::F32),
        );
        let w0n = gc.param("w0", Shape::new(&[p0c.len()], DType::U8));
        let w1n = gc.param("w1", Shape::new(&[p1c.len()], DType::U8));
        let t0 = gc.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![xac, w0n],
            Shape::new(&[m_chain, n_c], DType::F32),
        );
        let t1 = gc.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![xac, w1n],
            Shape::new(&[m_chain, n_c], DType::F32),
        );
        let t2 = gc.add_node(
            Op::Activation(Activation::Silu),
            vec![t0],
            Shape::new(&[m_chain, n_c], DType::F32),
        );
        gc.set_outputs(vec![t2, t1]);

        let mut c_cpuc = Session::new(Device::Cpu).compile(gc.clone());
        let mut c_metc = Session::new(Device::Metal).compile(gc);
        c_cpuc.set_param_typed("w0", &p0c, DType::U8);
        c_cpuc.set_param_typed("w1", &p1c, DType::U8);
        c_metc.set_param_typed("w0", &p0c, DType::U8);
        c_metc.set_param_typed("w1", &p1c, DType::U8);
        let cpu_c = c_cpuc.run(&[("x", xc.as_slice())]);
        let tol0 = 5e-3 * (1.0 + cpu_c[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max));
        let tol1 = 5e-3 * (1.0 + cpu_c[1].iter().map(|v| v.abs()).fold(0.0f32, f32::max));
        for iter in 0..10 {
            let met_c = c_metc.run(&[("x", xc.as_slice())]);
            let d0 = cpu_c[0]
                .iter()
                .zip(&met_c[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d1 = cpu_c[1]
                .iter()
                .zip(&met_c[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d0 <= tol0 && d1 <= tol1,
                "q8_multi chain m={m_chain} iter={iter}: d0={d0} (tol {tol0}), d1={d1} (tol {tol1})"
            );
        }
    }
}

#[test]
fn qwen4_hc_collapse_m8_q8_and_q6k_direct_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (m, k, d, hc) = (8usize, 256usize, 2048usize, 4usize);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.011).sin() * 0.6)
        .collect();
    let xn: Vec<f32> = (0..m * hc * d)
        .map(|i| ((i as f32) * 0.007).cos() * 0.5)
        .collect();

    for (label, scheme) in [
        ("q8_0", QuantScheme::GgufQ8_0),
        ("q6_k", QuantScheme::GgufQ6K),
    ] {
        let w_bytes: Vec<u8> = match scheme {
            QuantScheme::GgufQ8_0 => {
                let wf: Vec<f32> = (0..hc * d * k)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.3)
                    .collect();
                rlx_gguf::quantize(&wf, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 hc")
            }
            QuantScheme::GgufQ6K => {
                let mut out = Vec::with_capacity(hc * d * 210);
                for b in 0..(hc * d) {
                    let mut blk = vec![0u8; 210];
                    for (i, byte) in blk[..208].iter_mut().enumerate() {
                        *byte = ((i as u32)
                            .wrapping_mul(37)
                            .wrapping_add((b as u32).wrapping_mul(101))
                            & 0xff) as u8;
                    }
                    blk[208..210].copy_from_slice(
                        &half::f16::from_f32(0.002 * ((b % 7) as f32 + 1.0)).to_le_bytes(),
                    );
                    out.extend_from_slice(&blk);
                }
                out
            }
            _ => unreachable!(),
        };

        let mut g = Graph::new(&format!("hc_collapse_m8_{label}"));
        let x_n = g.input("lo", Shape::new(&[m, k], DType::F32));
        let w_q = g.param("w_up", Shape::new(&[w_bytes.len()], DType::U8));
        let xn_n = g.input("xn", Shape::new(&[1, m, hc, d], DType::F32));
        let gate = g.add_node(
            Op::DequantMatMul { scheme },
            vec![x_n, w_q],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![gate],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let xn_flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![xn_n],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let gated = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![xn_flat, sig],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let gated4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, d as i64],
            },
            vec![gated],
            Shape::new(&[1, m, hc, d], DType::F32),
        );
        let mean = g.add_node(
            Op::Reduce {
                op: ReduceOp::Mean,
                axes: vec![2],
                keep_dim: false,
            },
            vec![gated4],
            Shape::new(&[1, m, d], DType::F32),
        );
        g.set_outputs(vec![mean]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w_up", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("lo", &x), ("xn", &xn)]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w_up", &w_bytes, DType::U8);
            let metal = c_metal.run(&[("lo", &x), ("xn", &xn)]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "hc_collapse_m8_{label} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "hc_collapse_m8_{label} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
    }
}

#[test]
fn wave9_q8_small_n_splitk_direct_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _q8_small = rlx_ir::env::scoped("RLX_METAL_Q8_SMALL_N_SK", "1");
    let _q8_sk = rlx_ir::env::scoped("RLX_Q8_SK", "1");

    // Verify q8_sk_count enables split-K on small-N shapes even when RLX_Q8_SK is unset.
    {
        let _unset_sk = rlx_ir::env::scoped("RLX_Q8_SK", "0");
        assert!(
            icb::q8_sk_count(8, 8192, 4, QuantScheme::GgufQ8_0) > 1,
            "expected split-K on (m=8, k=8192, n=4)"
        );
        assert!(
            icb::q8_sk_count(8, 2048, 32, QuantScheme::GgufQ8_0) > 1,
            "expected split-K on (m=8, k=2048, n=32)"
        );
    }

    for &(m, k, n) in &[
        (8usize, 8192usize, 4usize),
        (8usize, 2048usize, 32usize),
        (8usize, 8192usize, 256usize),
        (5usize, 2048usize, 7usize),
        (2usize, 2048usize, 1usize),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.75)
            .collect();
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.007).cos() * 0.45)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8");

        let mut g = Graph::new(&format!("wave9_q8_sk_{m}_{k}_{n}"));
        let xn = g.input("x", Shape::new(&[m, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![xn],
            Shape::new(&[m, k], DType::F32),
        );
        let wn = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x_act, wn],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = (1e-2f32).max(2e-3 * peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w", &packed, DType::U8);
            let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave9_q8_small_n_sk m={m} k={k} n={n} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "wave9_q8_small_n_sk m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
    }

    // Swallowed-barrier / scratch race check: [T0(n=4,k=8192), T1(n=4,k=8192), T2(Silu(T0) + Silu(T1))]
    // under both RLX_Q8_MULTI=0 and RLX_Q8_MULTI=1 with RLX_USE_ICB=1.
    let (m_c, k_c, n_c) = (8usize, 8192usize, 4usize);
    let xc: Vec<f32> = (0..m_c * k_c)
        .map(|i| ((i as f32) * 0.017).cos() * 0.7)
        .collect();
    let w0c: Vec<f32> = (0..n_c * k_c)
        .map(|i| ((i as f32) * 0.009).sin() * 0.35)
        .collect();
    let w1c: Vec<f32> = (0..n_c * k_c)
        .map(|i| ((i as f32) * 0.015).cos() * 0.35)
        .collect();
    let p0c = rlx_gguf::quantize(&w0c, rlx_gguf::GgmlType::Q8_0).expect("quantize chain w0");
    let p1c = rlx_gguf::quantize(&w1c, rlx_gguf::GgmlType::Q8_0).expect("quantize chain w1");

    let mut gc = Graph::new("wave9_q8_small_n_chain");
    let xnc = gc.input("x", Shape::new(&[m_c, k_c], DType::F32));
    let xac = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![xnc],
        Shape::new(&[m_c, k_c], DType::F32),
    );
    let w0n = gc.param("w0", Shape::new(&[p0c.len()], DType::U8));
    let w1n = gc.param("w1", Shape::new(&[p1c.len()], DType::U8));
    let t0 = gc.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![xac, w0n],
        Shape::new(&[m_c, n_c], DType::F32),
    );
    let t1 = gc.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![xac, w1n],
        Shape::new(&[m_c, n_c], DType::F32),
    );
    let a0 = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![t0],
        Shape::new(&[m_c, n_c], DType::F32),
    );
    let a1 = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![t1],
        Shape::new(&[m_c, n_c], DType::F32),
    );
    let sum = gc.add_node(
        Op::Binary(BinaryOp::Add),
        vec![a0, a1],
        Shape::new(&[m_c, n_c], DType::F32),
    );
    gc.set_outputs(vec![sum, t1]);

    let mut c_cpuc = Session::new(Device::Cpu).compile(gc.clone());
    c_cpuc.set_param_typed("w0", &p0c, DType::U8);
    c_cpuc.set_param_typed("w1", &p1c, DType::U8);
    let cpu_c = c_cpuc.run(&[("x", xc.as_slice())]);
    let tol0 = (1e-2f32).max(2e-3 * cpu_c[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max));
    let tol1 = (1e-2f32).max(2e-3 * cpu_c[1].iter().map(|v| v.abs()).fold(0.0f32, f32::max));

    let _icb1 = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    for multi_flag in ["0", "1"] {
        let _multi = rlx_ir::env::scoped("RLX_Q8_MULTI", multi_flag);
        let mut c_metc = Session::new(Device::Metal).compile(gc.clone());
        c_metc.set_param_typed("w0", &p0c, DType::U8);
        c_metc.set_param_typed("w1", &p1c, DType::U8);
        for iter in 0..8 {
            let met_c = c_metc.run(&[("x", xc.as_slice())]);
            let d0 = cpu_c[0]
                .iter()
                .zip(&met_c[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d1 = cpu_c[1]
                .iter()
                .zip(&met_c[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d0 <= tol0 && d1 <= tol1,
                "wave9_q8_small_n_chain multi={multi_flag} iter={iter}: d0={d0} (tol {tol0}), d1={d1} (tol {tol1})"
            );
        }
    }
}

#[test]
fn wave9_moe_small_grouped_coalesced_iq4xs_q4k_direct_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _moe_small = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "1");
    let _coal = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_COALESCED", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );

    let experts = 256usize;
    let m = 64usize;
    // Hit mix covering len=8, len=5, len=3, len=2, len=1 clusters + out-of-range expert.
    let mut idx = Vec::with_capacity(m);
    idx.extend(std::iter::repeat_n(3.0f32, 8));
    idx.extend(std::iter::repeat_n(11.0f32, 5));
    idx.extend(std::iter::repeat_n(29.0f32, 3));
    idx.extend(std::iter::repeat_n(47.0f32, 2));
    idx.extend(std::iter::repeat_n(77.0f32, 2));
    for r in 20..63 {
        idx.push(((r * 5 + 3) % experts) as f32);
    }
    idx.push((experts + 7) as f32);
    assert_eq!(idx.len(), m);
    let idx_cpu: Vec<f32> = idx
        .iter()
        .map(|&v| if (v as usize) >= experts { 0.0 } else { v })
        .collect();
    let scales: Vec<f32> = (0..experts)
        .map(|e| 0.5 + ((e % 17) as f32) * 0.0625)
        .collect();

    let cases: &[(QuantScheme, rlx_gguf::GgmlType, &str, usize, usize, bool)] = &[
        (
            QuantScheme::GgufIQ4XS,
            rlx_gguf::GgmlType::IQ4XS,
            "IQ4XS_qwen4_shape",
            2048,
            512,
            false,
        ),
        (
            QuantScheme::GgufIQ4XS,
            rlx_gguf::GgmlType::IQ4XS,
            "IQ4XS_odd37",
            512,
            37,
            false,
        ),
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            "Q4K_nb2_qwen4_shape",
            512,
            2048,
            false,
        ),
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            "Q4K_nb4",
            1024,
            512,
            false,
        ),
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            "Q4K_odd37_nb2",
            512,
            37,
            false,
        ),
    ];

    let _ = scales;
    for &(scheme, ggml, label, k, n, use_scale) in cases {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.9)
            .collect();

        // Quantize 16 distinct expert slabs and tile across E=256 with unique f16 superblock
        // `d` scales at offset 0..2 so every expert is distinct while keeping debug CI fast.
        let distinct = 16usize;
        let w_row: Vec<f32> = (0..distinct * k * n)
            .map(|i| (((i % 1031) as f32) * 0.011).sin() * 0.35)
            .collect();
        let mut base_slabs = Vec::with_capacity(distinct);
        for e in 0..distinct {
            let slab = &w_row[e * k * n..(e + 1) * k * n];
            base_slabs.push(rlx_gguf::quantize(slab, ggml).expect("quantize"));
        }
        let blk_bytes = scheme.gguf_block_bytes() as usize;
        let slab_len = base_slabs[0].len();
        let mut packed = Vec::with_capacity(experts * slab_len);
        for e in 0..experts {
            let mut s = base_slabs[e % distinct].clone();
            let factor = 0.5f32 + ((e % 17) as f32) * 0.0625;
            for off in (0..s.len()).step_by(blk_bytes) {
                let d0 = half::f16::from_le_bytes([s[off], s[off + 1]]).to_f32();
                let d1 = half::f16::from_f32(d0 * factor).to_le_bytes();
                s[off] = d1[0];
                s[off + 1] = d1[1];
            }
            packed.extend_from_slice(&s);
        }

        let mut g = Graph::new(&format!("wave9_moe_{label}"));
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let e_in = g.input("e", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            Op::DequantGroupedMatMul { scheme },
            vec![x_in, w, e_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu
            .run(&[("x", x.as_slice()), ("e", idx_cpu.as_slice())])
            .remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w", &packed, DType::U8);
            let metal = c_metal
                .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
                .remove(0);

            let valid_rows = m - 1;
            let peak = cpu[..valid_rows * n]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let tol = (1e-3f32).max(1e-3 * peak);
            let max_abs = cpu[..valid_rows * n]
                .iter()
                .zip(&metal[..valid_rows * n])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave9_moe_coalesced {label} E={experts} m={m} k={k} n={n} scale={use_scale} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "wave9_moe_coalesced {label} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
            let tail_max = metal[(m - 1) * n..m * n]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                tail_max, 0.0,
                "out-of-range expert tail non-zero on {label}"
            );
        }

        // Verify ICB command count (Silu + 2-cmd grouped MoE = 3).
        let act = Thunk::ActivationInPlace {
            data: 0,
            len: (m * k) as u32,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        };
        let moe = Thunk::DequantGroupedMatMulGguf {
            input: 0,
            w_q: icb_weight_tag_dummy(),
            expert_idx: 2048,
            dst: 4096,
            m: m as u32,
            k_dim: k as u32,
            n: n as u32,
            num_experts: experts as u32,
            scheme,
            scale: use_scale.then_some(6144),
        };
        let segs = icb::compile_segments(&[act, moe], &arena, Some(&arena), &dev.device);
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0].segment.command_count, 3,
            "coalesced grouped m=64 uses 1+2 cmds"
        );
    }
}

#[test]
#[ignore]
fn wave9_local_metal_shape_microbench() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _moe_small = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "1");
    let _moe_steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");

    fn median_and_min_us(samples: &mut [f64], ops_per_run: usize) -> (f64, f64) {
        samples.sort_by(|a, b| a.total_cmp(b));
        let min_us = samples[0] / ops_per_run as f64;
        let p50_us = samples[samples.len() / 2] / ops_per_run as f64;
        (p50_us, min_us)
    }

    fn bench_q8_shape(
        m: usize,
        k: usize,
        n: usize,
        n_layers: usize,
        small_n_sk: &str,
        q8_sk: &str,
        icb_flag: &str,
    ) -> (f64, f64, u32) {
        let _small = rlx_ir::env::scoped("RLX_METAL_Q8_SMALL_N_SK", small_n_sk);
        let _sk = rlx_ir::env::scoped("RLX_Q8_SK", q8_sk);
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let sk = icb::q8_sk_count(m as u32, k as u32, n as u32, QuantScheme::GgufQ8_0);

        let mut g = Graph::new(&format!("bench_q8_{m}_{k}_{n}"));
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![x_in],
            Shape::new(&[m, k], DType::F32),
        );
        let mut params = Vec::with_capacity(n_layers);
        let mut outs = Vec::with_capacity(n_layers);
        let base_w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.007).sin() * 0.35)
            .collect();
        let base_p = rlx_gguf::quantize(&base_w, rlx_gguf::GgmlType::Q8_0).expect("q8");
        for li in 0..n_layers {
            let mut p = base_p.clone();
            p[0] ^= (li as u8).wrapping_mul(17);
            let wn = g.param(&format!("w{li}"), Shape::new(&[p.len()], DType::U8));
            params.push(p);
            outs.push(g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![x_act, wn],
                Shape::new(&[m, n], DType::F32),
            ));
        }
        g.set_outputs(outs);
        let mut sess = Session::new(Device::Metal).compile(g);
        for (li, p) in params.iter().enumerate() {
            sess.set_param_typed(&format!("w{li}"), p, DType::U8);
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).cos() * 0.8)
            .collect();
        for _ in 0..5 {
            let _ = sess.run(&[("x", x.as_slice())]);
        }
        let mut times = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            let _ = sess.run(&[("x", x.as_slice())]);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (p50, min) = median_and_min_us(&mut times, n_layers);
        (p50, min, sk)
    }

    fn bench_q8_serialized(
        m: usize,
        k: usize,
        n: usize,
        n_layers: usize,
        small_n_sk: &str,
        q8_sk: &str,
        icb_flag: &str,
    ) -> (f64, f64, u32) {
        let _small = rlx_ir::env::scoped("RLX_METAL_Q8_SMALL_N_SK", small_n_sk);
        let _sk = rlx_ir::env::scoped("RLX_Q8_SK", q8_sk);
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let sk = icb::q8_sk_count(m as u32, k as u32, n as u32, QuantScheme::GgufQ8_0);

        let mut g = Graph::new(&format!("bench_q8_ser_{m}_{k}_{n}"));
        let mut cur_x = g.input("x", Shape::new(&[m, k], DType::F32));
        let eps = g.input("eps", Shape::new(&[1, 1], DType::F32));
        let mut params = Vec::with_capacity(n_layers);
        let base_w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.007).sin() * 0.35)
            .collect();
        let base_p = rlx_gguf::quantize(&base_w, rlx_gguf::GgmlType::Q8_0).expect("q8");
        for li in 0..n_layers {
            let mut p = base_p.clone();
            p[0] ^= (li as u8).wrapping_mul(17);
            let wn = g.param(&format!("w{li}"), Shape::new(&[p.len()], DType::U8));
            params.push(p);
            let y = g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![cur_x, wn],
                Shape::new(&[m, n], DType::F32),
            );
            let red = g.add_node(
                Op::Reduce {
                    op: ReduceOp::Sum,
                    axes: vec![1],
                    keep_dim: true,
                },
                vec![y],
                Shape::new(&[m, 1], DType::F32),
            );
            let scaled = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![red, eps],
                Shape::new(&[m, 1], DType::F32),
            );
            cur_x = g.add_node(
                Op::Binary(BinaryOp::Add),
                vec![cur_x, scaled],
                Shape::new(&[m, k], DType::F32),
            );
        }
        g.set_outputs(vec![cur_x]);
        let mut sess = Session::new(Device::Metal).compile(g);
        for (li, p) in params.iter().enumerate() {
            sess.set_param_typed(&format!("w{li}"), p, DType::U8);
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).cos() * 0.8)
            .collect();
        let eps_v = [1e-7f32];
        for _ in 0..5 {
            let _ = sess.run(&[("x", x.as_slice()), ("eps", &eps_v)]);
        }
        let mut times = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            let _ = sess.run(&[("x", x.as_slice()), ("eps", &eps_v)]);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (p50, min) = median_and_min_us(&mut times, n_layers);
        (p50, min, sk)
    }

    fn bench_moe_shape(
        scheme: QuantScheme,
        ggml: rlx_gguf::GgmlType,
        m: usize,
        k: usize,
        n: usize,
        experts: usize,
        n_layers: usize,
        coalesced_flag: &str,
        icb_flag: &str,
    ) -> (f64, f64) {
        let _coal = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_COALESCED", coalesced_flag);
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);

        let w_row: Vec<f32> = (0..experts * k * n)
            .map(|i| (((i % 1031) as f32) * 0.011).sin() * 0.35)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.9)
            .collect();
        // Realistic Qwen4 m=8 top-8 sparse routing across E=256 (few small collisions).
        let idx: Vec<f32> = (0..m)
            .map(|r| ((r * 13 + r / 17) % experts) as f32)
            .collect();

        let mut base_packed = Vec::new();
        for e in 0..experts {
            let slab = &w_row[e * k * n..(e + 1) * k * n];
            base_packed.extend(rlx_gguf::quantize(slab, ggml).expect("quantize moe"));
        }

        let mut g = Graph::new(&format!("bench_moe_{coalesced_flag}_{k}_{n}"));
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let e_in = g.input("e", Shape::new(&[m], DType::F32));
        let mut params = Vec::with_capacity(n_layers);
        let mut outs = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let mut p = base_packed.clone();
            p[0] ^= (li as u8).wrapping_mul(13);
            let wn = g.param(&format!("w{li}"), Shape::new(&[p.len()], DType::U8));
            params.push(p);
            outs.push(g.add_node(
                Op::DequantGroupedMatMul { scheme },
                vec![x_in, wn, e_in],
                Shape::new(&[m, n], DType::F32),
            ));
        }
        g.set_outputs(outs);
        let mut sess = Session::new(Device::Metal).compile(g);
        for (li, p) in params.iter().enumerate() {
            sess.set_param_typed(&format!("w{li}"), p, DType::U8);
        }
        for _ in 0..5 {
            let _ = sess.run(&[("x", x.as_slice()), ("e", idx.as_slice())]);
        }
        let mut times = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            let _ = sess.run(&[("x", x.as_slice()), ("e", idx.as_slice())]);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        median_and_min_us(&mut times, n_layers)
    }

    eprintln!("=== Wave 9 Local Apple Silicon Metal Shape Microbench ===");
    for &(m, k, n, layers) in &[
        (8usize, 8192usize, 4usize, 40usize),
        (8usize, 2048usize, 32usize, 30usize),
        (8usize, 8192usize, 256usize, 20usize),
    ] {
        for icb_flag in ["1", "0"] {
            let (w8_p50, w8_min, sk8) = bench_q8_shape(m, k, n, layers, "0", "0", icb_flag);
            let (w9_p50, w9_min, sk9) = bench_q8_shape(m, k, n, layers, "1", "1", icb_flag);
            eprintln!(
                "Q8_0_parallel(m={m}, k={k}, n={n}, layers={layers}, icb={icb_flag}): wave8(sk={sk8}) p50={w8_p50:.1}us min={w8_min:.1}us | wave9(sk={sk9}) p50={w9_p50:.1}us min={w9_min:.1}us | speedup={:.2}x",
                w8_p50 / w9_p50.max(0.01)
            );
        }
    }
    eprintln!("--- Serialized per-layer dependency chain (final Wave 9 sk vs Wave 8) ---");
    for &(m, k, n, layers) in &[
        (8usize, 8192usize, 4usize, 20usize),
        (8usize, 2048usize, 32usize, 20usize),
        (8usize, 8192usize, 256usize, 20usize),
    ] {
        for icb_flag in ["1", "0"] {
            let w8_q8_sk = if n >= 128 { "1" } else { "0" };
            let (w8_p50, w8_min, sk8) = bench_q8_serialized(
                m,
                k,
                n,
                layers,
                "0",
                if n >= 128 { "0" } else { "0" },
                icb_flag,
            );
            let (w9_p50, w9_min, sk9) =
                bench_q8_serialized(m, k, n, layers, "1", w8_q8_sk, icb_flag);
            eprintln!(
                "Q8_0_ser(m={m}, k={k}, n={n}, layers={layers}, icb={icb_flag}): wave8(sk={sk8}) p50={w8_p50:.1}us min={w8_min:.1}us | wave9(sk={sk9}) p50={w9_p50:.1}us min={w9_min:.1}us | speedup={:.2}x",
                w8_p50 / w9_p50.max(0.01)
            );
        }
    }

    for &(scheme, ggml, name, m, k, n, e, layers) in &[
        (
            QuantScheme::GgufIQ4XS,
            rlx_gguf::GgmlType::IQ4XS,
            "IQ4XS",
            64usize,
            2048usize,
            512usize,
            256usize,
            4usize,
        ),
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            "Q4K",
            64usize,
            512usize,
            2048usize,
            256usize,
            4usize,
        ),
    ] {
        for icb_flag in ["1", "0"] {
            let (w8_p50, w8_min) = bench_moe_shape(scheme, ggml, m, k, n, e, layers, "0", icb_flag);
            let (w9_p50, w9_min) = bench_moe_shape(scheme, ggml, m, k, n, e, layers, "1", icb_flag);
            eprintln!(
                "MoE_{name}(m={m}, k={k}, n={n}, E={e}, layers={layers}, icb={icb_flag}): wave8(m8_f16) p50={w8_p50:.1}us min={w8_min:.1}us | wave9(m8_sg) p50={w9_p50:.1}us min={w9_min:.1}us | speedup={:.2}x",
                w8_p50 / w9_p50.max(0.01)
            );
        }
    }
}

#[test]
fn wave10_gdn_coalesced_direct_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    for &(s, h, carry, gpc, with_ckpt) in &[
        (1usize, 32usize, true, false, false),
        (8usize, 32usize, true, true, false),
        (8usize, 16usize, false, true, false),
        (8usize, 32usize, true, false, true),
    ] {
        let (b, n) = (1usize, 128usize);
        let out_elems = b * s * h * n;
        let ckpt_elems = if with_ckpt && carry { out_elems * n } else { 0 };
        let state_elems = b * h * n * n;
        let g_elems = if gpc { out_elems } else { b * s * h };

        let q: Vec<f32> = (0..out_elems)
            .map(|i| ((i as f32) * 0.017).sin() * 0.25)
            .collect();
        let k: Vec<f32> = (0..out_elems)
            .map(|i| ((i as f32) * 0.023).cos() * 0.25)
            .collect();
        let v: Vec<f32> = (0..out_elems)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let g: Vec<f32> = (0..g_elems)
            .map(|i| -0.05 - ((i % 21) as f32) * 0.01)
            .collect();
        let beta: Vec<f32> = (0..b * s * h)
            .map(|i| 0.1 + ((i % 9) as f32) * 0.05)
            .collect();
        let state: Vec<f32> = (0..state_elems)
            .map(|i| ((i as f32) * 0.007).sin() * 0.15)
            .collect();

        let mut g_ir = Graph::new(&format!("wave10_gdn_{s}_{h}_{carry}_{gpc}_{with_ckpt}"));
        let q_in = g_ir.input("q", Shape::new(&[b, s, h, n], DType::F32));
        let k_in = g_ir.input("k", Shape::new(&[b, s, h, n], DType::F32));
        let v_in = g_ir.input("v", Shape::new(&[b, s, h, n], DType::F32));
        let g_in = g_ir.input(
            "g",
            if gpc {
                Shape::new(&[b, s, h, n], DType::F32)
            } else {
                Shape::new(&[b, s, h], DType::F32)
            },
        );
        let beta_in = g_ir.input("beta", Shape::new(&[b, s, h], DType::F32));
        let mut inputs = vec![q_in, k_in, v_in, g_in, beta_in];
        if carry {
            inputs.push(g_ir.input("state", Shape::new(&[b, h, n, n], DType::F32)));
        }
        let y = g_ir.add_node(
            Op::GatedDeltaNet {
                state_size: n,
                carry_state: carry,
                gate_per_channel: gpc,
            },
            inputs,
            if with_ckpt && carry {
                Shape::new(&[out_elems + ckpt_elems], DType::F32)
            } else {
                Shape::new(&[b, s, h, n], DType::F32)
            },
        );
        g_ir.set_outputs(vec![y]);

        let mut feeds: Vec<(&str, &[f32])> = vec![
            ("q", q.as_slice()),
            ("k", k.as_slice()),
            ("v", v.as_slice()),
            ("g", g.as_slice()),
            ("beta", beta.as_slice()),
        ];
        if carry {
            feeds.push(("state", state.as_slice()));
        }
        let mut c_cpu = Session::new(Device::Cpu).compile(g_ir.clone());
        let cpu = c_cpu.run(&feeds).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g_ir.clone());
            let metal = c_metal.run(&feeds).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave10_gdn_coal s={s} h={h} carry={carry} gpc={gpc} ckpt={with_ckpt} icb={icb_flag}: max_abs={max_abs:.6e}"
            );
            assert!(max_abs <= 1e-4, "wave10_gdn_coal max_abs={max_abs}");
        }
    }
}

#[test]
fn wave10_sgemm_f32_m16_coal_and_sk_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _coal = rlx_ir::env::scoped("RLX_METAL_SGEMM_M16_COAL", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    for &(m, k, n) in &[
        (8usize, 2048usize, 257usize),
        (9usize, 2048usize, 256usize),
        (9usize, 4096usize, 2048usize),
        (8usize, 2048usize, 4096usize),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.007).cos() * 0.3)
            .collect();

        let mut g = Graph::new(&format!("wave10_sgemm_m16_{m}_{k}_{n}"));
        let a_in = g.input("a", Shape::new(&[m, k], DType::F32));
        let a_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![a_in],
            Shape::new(&[m, k], DType::F32),
        );
        let b_p = g.param("b", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(
            Op::MatMul,
            vec![a_act, b_p],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("b", &b);
        let cpu = c_cpu.run(&[("a", a.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param("b", &b);
            let metal = c_metal.run(&[("a", a.as_slice())]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!("wave10_sgemm_m16 m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs:.6e}");
            assert!(max_abs <= 1e-3, "wave10_sgemm_m16 max_abs={max_abs}");
        }
    }

    // Concurrent-sibling + downstream consumer chain in ICB for split-K scratch safety:
    // [T0(m=9,k=2048,n=256), T1(m=9,k=2048,n=256), T2=Silu(T0)+Silu(T1)].
    let (mc, kc, nc) = (9usize, 2048usize, 256usize);
    let ac: Vec<f32> = (0..mc * kc)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let b0: Vec<f32> = (0..kc * nc)
        .map(|i| ((i as f32) * 0.009).cos() * 0.3)
        .collect();
    let b1: Vec<f32> = (0..kc * nc)
        .map(|i| ((i as f32) * 0.017).sin() * 0.3)
        .collect();

    let mut gc = Graph::new("wave10_sgemm_sk_siblings");
    let ain = gc.input("a", Shape::new(&[mc, kc], DType::F32));
    let aact = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![ain],
        Shape::new(&[mc, kc], DType::F32),
    );
    let b0p = gc.param("b0", Shape::new(&[kc, nc], DType::F32));
    let b1p = gc.param("b1", Shape::new(&[kc, nc], DType::F32));
    let t0 = gc.add_node(
        Op::MatMul,
        vec![aact, b0p],
        Shape::new(&[mc, nc], DType::F32),
    );
    let t1 = gc.add_node(
        Op::MatMul,
        vec![aact, b1p],
        Shape::new(&[mc, nc], DType::F32),
    );
    let s0 = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![t0],
        Shape::new(&[mc, nc], DType::F32),
    );
    let s1 = gc.add_node(
        Op::Activation(Activation::Silu),
        vec![t1],
        Shape::new(&[mc, nc], DType::F32),
    );
    let out = gc.add_node(
        Op::Binary(BinaryOp::Add),
        vec![s0, s1],
        Shape::new(&[mc, nc], DType::F32),
    );
    gc.set_outputs(vec![out, t1]);

    let mut c_cpuc = Session::new(Device::Cpu).compile(gc.clone());
    c_cpuc.set_param("b0", &b0);
    c_cpuc.set_param("b1", &b1);
    let cpu_c = c_cpuc.run(&[("a", ac.as_slice())]);

    let _icb1 = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let mut c_metc = Session::new(Device::Metal).compile(gc);
    c_metc.set_param("b0", &b0);
    c_metc.set_param("b1", &b1);
    for iter in 0..8 {
        let met_c = c_metc.run(&[("a", ac.as_slice())]);
        let d0 = cpu_c[0]
            .iter()
            .zip(&met_c[0])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let d1 = cpu_c[1]
            .iter()
            .zip(&met_c[1])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d0 <= 1e-3 && d1 <= 1e-3,
            "wave10_sgemm_sk_siblings iter={iter}: d0={d0}, d1={d1}"
        );
    }
}

#[test]
fn wave10_topk_argmax_split_direct_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _split = rlx_ir::env::scoped("RLX_METAL_ARGMAX_SPLIT", "1");
    for &(rows, dim) in &[(8usize, 248_320usize), (8usize, 4099usize)] {
        let mut x: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 37) % 997) as f32) * 0.001 - 0.5)
            .collect();
        // Inject deliberate equal-max ties across splits on rows 0 and 1: lower index must win.
        x[123] = 42.5;
        x[dim - 17] = 42.5;
        x[dim + 2500] = 42.5;
        x[dim + 100] = 42.5;

        let mut g = Graph::new(&format!("wave10_argmax_{rows}_{dim}"));
        let x_in = g.input("x", Shape::new(&[1, rows, dim], DType::F32));
        let y = g.add_node(
            Op::TopK { k: 1 },
            vec![x_in],
            Shape::new(&[1, rows, 1], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);
            assert_eq!(
                cpu, metal,
                "wave10_argmax rows={rows} dim={dim} icb={icb_flag}"
            );
        }
    }
}

#[test]
fn wave10_icb_moe_route_dedup_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _moe_small = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "1");
    let _coal = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_COALESCED", "1");
    let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );

    let (m, k, inter, experts) = (64usize, 256usize, 256usize, 32usize);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.7)
        .collect();
    let idx: Vec<f32> = (0..m)
        .map(|r| ((r * 7 + (r / 4)) % experts) as f32)
        .collect();

    let pack_bank = |rows: usize, cols: usize, ggml: rlx_gguf::GgmlType, seed: f32| -> Vec<u8> {
        let mut packed = Vec::new();
        for e in 0..experts {
            let e_seed = seed + (e as f32) * 0.37;
            let w_e: Vec<f32> = (0..rows * cols)
                .map(|i| ((((i % 787) as f32) + e_seed) * 0.013 + (e as f32) * 0.19).sin() * 0.15)
                .collect();
            packed.extend(rlx_gguf::quantize(&w_e, ggml).expect("q"));
        }
        packed
    };
    let wg = pack_bank(k, inter, rlx_gguf::GgmlType::IQ4XS, 1.0);
    let wu = pack_bank(k, inter, rlx_gguf::GgmlType::IQ4XS, 5.0);
    let wd = pack_bank(inter, k, rlx_gguf::GgmlType::Q4K, 9.0);

    let mut g = Graph::new("wave10_moe_route_dedup");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let e_in = g.input("e", Shape::new(&[m], DType::F32));
    let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
    let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
    let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
    let gate = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![x_in, wg_p, e_in],
        Shape::new(&[m, inter], DType::F32),
    );
    let up = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![x_in, wu_p, e_in],
        Shape::new(&[m, inter], DType::F32),
    );
    let gate_a = g.add_node(
        Op::Activation(Activation::Silu),
        vec![gate],
        Shape::new(&[m, inter], DType::F32),
    );
    let sw = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gate_a, up],
        Shape::new(&[m, inter], DType::F32),
    );
    let down = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![sw, wd_p, e_in],
        Shape::new(&[m, k], DType::F32),
    );
    // Mutate `e_in` offset destination by appending another MoE with different `expert_idx` slot written by Add.
    let e2 = g.add_node(
        Op::Activation(Activation::Abs),
        vec![e_in],
        Shape::new(&[m], DType::F32),
    );
    let gate2 = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![down, wg_p, e2],
        Shape::new(&[m, inter], DType::F32),
    );
    g.set_outputs(vec![down, gate2]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param_typed("wg", &wg, DType::U8);
    c_cpu.set_param_typed("wu", &wu, DType::U8);
    c_cpu.set_param_typed("wd", &wd, DType::U8);
    let cpu = c_cpu.run(&[("x", x.as_slice()), ("e", idx.as_slice())]);

    let mut met_direct: Option<Vec<Vec<f32>>> = None;
    for &(icb_flag, reuse_flag) in &[("0", "0"), ("1", "0"), ("1", "1")] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", reuse_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        c_met.set_param_typed("wg", &wg, DType::U8);
        c_met.set_param_typed("wu", &wu, DType::U8);
        c_met.set_param_typed("wd", &wd, DType::U8);
        let met = c_met.run(&[("x", x.as_slice()), ("e", idx.as_slice())]);

        for i in 0..2 {
            let peak = cpu[i].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_abs = cpu[i]
                .iter()
                .zip(&met[i])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "route_dedup icb={icb_flag} reuse={reuse_flag} out[{i}] peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= 1e-3 * (1.0 + peak),
                "route_dedup icb={icb_flag} reuse={reuse_flag} out[{i}] max_abs={max_abs}"
            );
            if let Some(ref direct) = met_direct {
                let d_abs = direct[i]
                    .iter()
                    .zip(&met[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "route_dedup icb={icb_flag} reuse={reuse_flag} vs direct out[{i}] d_abs={d_abs:.6e}"
                );
                assert!(
                    d_abs <= 1e-5,
                    "route_dedup icb={icb_flag} reuse={reuse_flag} vs direct out[{i}] d_abs={d_abs}"
                );
            }
        }
        if met_direct.is_none() {
            met_direct = Some(met);
        }
    }

    // Direct ICB command count check + invalidation when an intervening op overwrites `expert_idx`:
    // Sequence: [moe_g(e=2048), moe_u(e=2048), Silu(d), moe_d(e=2048), Silu(e=2048), moe_g2(e=2048)]
    // -> moe_u skips (1 cmd), moe_d skips (1 cmd), Silu(2048) writes `e` -> moe_g2 MUST re-route (2 cmds) => 2+1+1+1+1+2 = 8 cmds (vs 10 without reuse).
    let mk_moe = |dst: usize, scheme: QuantScheme| Thunk::DequantGroupedMatMulGguf {
        input: 0,
        w_q: icb_weight_tag_dummy(),
        expert_idx: 2048,
        dst,
        m: 64,
        k_dim: 256,
        n: 256,
        num_experts: 32,
        scheme,
        scale: None,
    };
    let thunks = vec![
        mk_moe(4096, QuantScheme::GgufIQ4XS),
        mk_moe(8192, QuantScheme::GgufIQ4XS),
        Thunk::ActivationInPlace {
            data: 4096,
            len: 64 * 256,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        },
        mk_moe(12288, QuantScheme::GgufQ4K),
        Thunk::ActivationInPlace {
            data: 2048,
            len: 64,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        },
        mk_moe(16384, QuantScheme::GgufIQ4XS),
    ];
    let segs = icb::compile_segments(&thunks, &arena, Some(&arena), &dev.device);
    assert_eq!(segs.len(), 1);
    assert_eq!(
        segs[0].segment.command_count, 8,
        "expected 2 route skips saving 2 cmds (10 -> 8)"
    );

    let _no_reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "0");
    let segs_off = icb::compile_segments(&thunks, &arena, Some(&arena), &dev.device);
    assert_eq!(segs_off.len(), 1);
    assert_eq!(segs_off[0].segment.command_count, 10);
}

#[test]
fn wave11a_hc_combine_rms_norm_mix_m8_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (hc, d, n0, n1) = (4usize, 2048usize, 256usize, 4usize);
    let wf0: Vec<f32> = (0..n0 * hc * d)
        .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.005)
        .collect();
    let wf1: Vec<f32> = (0..n1 * hc * d)
        .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.006)
        .collect();
    let w0_bytes = rlx_gguf::quantize(&wf0, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
    let w1_bytes = rlx_gguf::quantize(&wf1, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");
    let gamma_vals: Vec<f32> = (0..hc * d)
        .map(|i| 0.8 + 0.4 * ((i as f32) * 0.003).sin())
        .collect();
    let ones_vals = vec![1.0f32; d];
    let zeros_vals = vec![0.0f32; d];

    for &(m, use_gated_residual, two_projs) in &[
        (1usize, false, true),
        (4usize, false, true),
        (8usize, false, true),
        (8usize, false, false),
    ] {
        let res_vals: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        let y_vals: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let inj_vals: Vec<f32> = (0..m * hc)
            .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 1.2)
            .collect();

        let mut g = Graph::new(&format!(
            "wave11a_hc_combine_m{m}_gr{use_gated_residual}_p2_{two_projs}"
        ));
        let res = g.input("res", Shape::new(&[1, m, hc, d], DType::F32));
        let y = g.input("y", Shape::new(&[1, m, d], DType::F32));
        let inj_raw = g.input("inj_raw", Shape::new(&[m, hc], DType::F32));
        let gamma = g.param("gamma", Shape::new(&[hc * d], DType::F32));
        let ones = g.param("ones", Shape::new(&[d], DType::F32));
        let zeros = g.param("zeros", Shape::new(&[d], DType::F32));
        let w0 = g.param("w0", Shape::new(&[w0_bytes.len()], DType::U8));
        let w1 = two_projs.then(|| g.param("w1", Shape::new(&[w1_bytes.len()], DType::U8)));
        let inv_hc = g.add_node(
            Op::Constant {
                data: 0.25f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let two = g.add_node(
            Op::Constant {
                data: 2.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );

        let inj_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_raw, inv_hc],
            Shape::new(&[m, hc], DType::F32),
        );
        let inj_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![inj_s],
            Shape::new(&[m, hc], DType::F32),
        );
        let inj = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_sig, two],
            Shape::new(&[m, hc], DType::F32),
        );
        let w4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, 1],
            },
            vec![inj],
            Shape::new(&[1, m, hc, 1], DType::F32),
        );
        let y4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 1, d as i64],
            },
            vec![y],
            Shape::new(&[1, m, 1, d], DType::F32),
        );
        let comb = if use_gated_residual {
            g.add_node(
                Op::GatedResidual,
                vec![res, y4, w4],
                Shape::new(&[1, m, hc, d], DType::F32),
            )
        } else {
            let placed = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![y4, w4],
                Shape::new(&[1, m, hc, d], DType::F32),
            );
            g.add_node(
                Op::Binary(BinaryOp::Add),
                vec![res, placed],
                Shape::new(&[1, m, hc, d], DType::F32),
            )
        };
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, hc as i64, d as i64],
            },
            vec![comb],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat, ones, zeros],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let g2 = g.add_node(
            Op::Reshape {
                new_shape: vec![hc as i64, d as i64],
            },
            vec![gamma],
            Shape::new(&[hc, d], DType::F32),
        );
        let scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, g2],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let norm_out = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![scaled],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let out0_raw = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0],
            Shape::new(&[m, n0], DType::F32),
        );
        let out0_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![out0_raw, inv_hc],
            Shape::new(&[m, n0], DType::F32),
        );
        let out0 = g.add_node(
            Op::Activation(Activation::Silu),
            vec![out0_s],
            Shape::new(&[m, n0], DType::F32),
        );
        let mut outs = vec![comb, norm_out, out0];
        if let Some(w1_id) = w1 {
            outs.push(g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![norm_out, w1_id],
                Shape::new(&[m, n1], DType::F32),
            ));
        }
        g.set_outputs(outs);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("gamma", &gamma_vals);
        c_cpu.set_param("ones", &ones_vals);
        c_cpu.set_param("zeros", &zeros_vals);
        c_cpu.set_param_typed("w0", &w0_bytes, DType::U8);
        if two_projs {
            c_cpu.set_param_typed("w1", &w1_bytes, DType::U8);
        }
        let cpu = c_cpu.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);

        let mut direct_out: Option<Vec<Vec<f32>>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("gamma", &gamma_vals);
            c_met.set_param("ones", &ones_vals);
            c_met.set_param("zeros", &zeros_vals);
            c_met.set_param_typed("w0", &w0_bytes, DType::U8);
            if two_projs {
                c_met.set_param_typed("w1", &w1_bytes, DType::U8);
            }
            let met = c_met.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);
            assert_eq!(met.len(), cpu.len());
            for i in 0..cpu.len() {
                let peak = cpu[i].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_abs = cpu[i]
                    .iter()
                    .zip(&met[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "hc_combine_mix m={m} p2={two_projs} icb={icb_flag} out[{i}] peak={peak:.4} max_abs={max_abs:.6e}"
                );
                let tol = if i >= 2
                    && (m == 1
                        || rlx_ir::env::var("RLX_METAL_HC_MIX_MMA").as_deref() != Some("0"))
                {
                    1e-2 * (1.0 + peak)
                } else {
                    2e-4 * (1.0 + peak)
                };
                assert!(
                    max_abs <= tol,
                    "hc_combine_mix m={m} icb={icb_flag} out[{i}] max_abs={max_abs} > tol={tol}"
                );
                if let Some(ref dir) = direct_out {
                    let d_abs = dir[i]
                        .iter()
                        .zip(&met[i])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert_eq!(
                        d_abs, 0.0,
                        "hc_combine_mix m={m} icb vs direct out[{i}] d_abs={d_abs}"
                    );
                }
            }
            if direct_out.is_none() {
                direct_out = Some(met);
            }
        }
    }

    // Verify ICB command counts for m=1 (1 cmd) vs m=8 (2 cmds), paired with 1 ActivationInPlace so run.len() >= MIN_ICB_RUN.
    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );
    let act = Thunk::ActivationInPlace {
        data: 0,
        len: 256,
        act: Activation::Silu,
        dt: rlx_metal::thunk::HalfFlag::F32,
    };
    for (m, expected_cmds) in [
        (1u32, 2u64),
        (
            8u32,
            if rlx_ir::env::var("RLX_METAL_HC_MIX_MMA").as_deref() != Some("0") {
                4u64
            } else {
                3u64
            },
        ),
    ] {
        let th = Thunk::Qwen4HcCombineRmsNormMix {
            args: rlx_metal::qwen4_prep::Qwen4HcCombineMixArgs {
                res_off: 0,
                y_off: 0,
                inject_off: 0,
                gamma_off: 0,
                combine_out_off: 0,
                norm_out_off: 0,
                w0_byte_off: 0,
                w1_byte_off: 0,
                out0_off: 0,
                out1_off: 0,
                n0: 256,
                n1: 4,
                hc: 4,
                d: 2048,
                inv_hc: 0.25,
                eps: 1e-6,
                silu_scale0: 0.25,
                m,
            },
            w0_q: icb_weight_tag_dummy(),
            w1_q: icb_weight_tag_dummy(),
        };
        let segs = icb::compile_segments(&[act.clone(), th], &arena, Some(&arena), &dev.device);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].segment.command_count, expected_cmds);
    }
}

#[test]
fn wave11a_q5k_q6k_m8_vec_and_icb_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    for &(scheme, ggml, m, k, n) in &[
        (
            QuantScheme::GgufQ5K,
            rlx_gguf::GgmlType::Q5K,
            8usize,
            2048usize,
            4096usize,
        ),
        (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, 8, 2048, 8192),
        (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, 3, 512, 13),
        (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, 8, 2048, 4096),
        (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, 3, 512, 13),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 131) as f32 - 65.0) * 0.01)
            .collect();
        let w_bytes: Vec<u8> = match ggml {
            rlx_gguf::GgmlType::Q5K => {
                let wf: Vec<f32> = (0..n * k)
                    .map(|i| (((i * 23 + 11) % 97) as f32 - 48.0) * 0.008)
                    .collect();
                rlx_gguf::quantize(&wf, ggml).expect("quantize q5k")
            }
            rlx_gguf::GgmlType::Q6K => {
                let nb = k / 256;
                let mut out = Vec::with_capacity(n * nb * 210);
                for row in 0..n {
                    for b in 0..nb {
                        let mut blk = vec![0u8; 210];
                        for (i, byte) in blk[..208].iter_mut().enumerate() {
                            *byte = (((i as u32)
                                .wrapping_mul(37)
                                .wrapping_add(((row * nb + b) as u32).wrapping_mul(101)))
                                & 0xff) as u8;
                        }
                        blk[208..210].copy_from_slice(
                            &half::f16::from_f32(0.002 * (((row + b) % 7) as f32 + 1.0))
                                .to_le_bytes(),
                        );
                        out.extend_from_slice(&blk);
                    }
                }
                out
            }
            _ => unreachable!(),
        };

        let mut g = Graph::new(&format!("q5k_q6k_m8_vec_{ggml:?}_{m}_{k}_{n}"));
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w_p = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul { scheme },
            vec![x_in, w_p],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        let mut direct_out: Option<Vec<f32>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &w_bytes, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "q5k_q6k_m8_vec {ggml:?} ({m},{k},{n}) icb={icb_flag} peak={peak:.4} max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= tol,
                "{ggml:?} ({m},{k},{n}) icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
            if let Some(ref dir) = direct_out {
                let d_abs = dir
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    d_abs, 0.0,
                    "{ggml:?} ({m},{k},{n}) icb vs direct d_abs={d_abs}"
                );
            } else {
                direct_out = Some(met);
            }
        }
    }
}

#[test]
fn wave12a_gdn_lazy_fused3_checkpoints_and_gated_norm_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let f = DType::F32;
    let (nk, nv, n) = (2usize, 4usize, 128usize);
    let key_dim = nk * n;
    let val_dim = nv * n;
    let conv_dim = 2 * key_dim + val_dim;
    let seq = 8usize;

    for with_pad in [false, true] {
        let mut g = Graph::new(&format!("wave12a_gdn_ckpt_pad_{with_pad}"));
        let x = g.input("x", Shape::new(&[1, seq, conv_dim], f));
        let conv_in = g.input("conv_in", Shape::new(&[1, 3, conv_dim], f));
        let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
        let alpha = g.input("alpha", Shape::new(&[seq, nv], f));
        let beta_pre = g.input("beta", Shape::new(&[seq, nv], f));
        let z_in = g.input("z", Shape::new(&[seq, val_dim], f));
        let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
        let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
        let scan_st = g.input("scan_state", Shape::new(&[1, nv, n, n], f));
        let norm_g = g.param("ssm_norm", Shape::new(&[n], f));
        let norm_zb = g.param("ssm_norm.zb", Shape::new(&[n], f));
        let ones = g.param("l2_ones", Shape::new(&[n], f));
        let zeros = g.param("l2_zeros", Shape::new(&[n], f));
        let inv_sqrt_n = g.param("gdn.q_l2.inv_sqrt_n", Shape::new(&[1], f));
        let pad_in = if with_pad {
            Some(g.input("pad_keep", Shape::new(&[seq], f)))
        } else {
            None
        };

        let w2 = g.add_node(
            Op::Reshape {
                new_shape: vec![conv_dim as i64, 4],
            },
            vec![conv_w],
            Shape::new(&[conv_dim, 4], f),
        );
        let padded = g.add_node(
            Op::Concat { axis: 1 },
            vec![conv_in, x],
            Shape::new(&[1, 3 + seq, conv_dim], f),
        );
        let mut acc: Option<NodeId> = None;
        for j in 0..4usize {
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
                Some(a) => g.add_node(
                    Op::Binary(BinaryOp::Add),
                    vec![a, term],
                    Shape::new(&[1, seq, conv_dim], f),
                ),
                None => term,
            });
        }
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![acc.unwrap()],
            Shape::new(&[1, seq, conv_dim], f),
        );

        let q_p = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 0,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, key_dim], f),
        );
        let k_p = g.add_node(
            Op::Narrow {
                axis: 2,
                start: key_dim,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, key_dim], f),
        );
        let v_p = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 2 * key_dim,
                len: val_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, val_dim], f),
        );

        let l2 = |g: &mut Graph, inp: NodeId| {
            let r = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, seq as i64, nk as i64, n as i64],
                },
                vec![inp],
                Shape::new(&[1, seq, nk, n], f),
            );
            let rn = g.add_node(
                Op::RmsNorm {
                    axis: -1,
                    eps: 1e-6 / n as f32,
                },
                vec![r, ones, zeros],
                Shape::new(&[1, seq, nk, n], f),
            );
            g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![rn, inv_sqrt_n],
                Shape::new(&[1, seq, nk, n], f),
            )
        };
        let q_l2 = l2(&mut g, q_p);
        let k_l2 = l2(&mut g, k_p);
        let q_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![q_l2; nv / nk],
            Shape::new(&[1, seq, nv, n], f),
        );
        let k_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![k_l2; nv / nk],
            Shape::new(&[1, seq, nv, n], f),
        );
        let v4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64, n as i64],
            },
            vec![v_p],
            Shape::new(&[1, seq, nv, n], f),
        );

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
        let g_raw = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![ssm_a, sp],
            Shape::new(&[seq, nv], f),
        );
        let b_raw = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![beta_pre],
            Shape::new(&[seq, nv], f),
        );
        let (g_masked, b_masked) = if let Some(pk) = pad_in {
            let pk_r = g.add_node(
                Op::Reshape {
                    new_shape: vec![seq as i64, 1],
                },
                vec![pk],
                Shape::new(&[seq, 1], f),
            );
            (
                g.add_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![g_raw, pk_r],
                    Shape::new(&[seq, nv], f),
                ),
                g.add_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![b_raw, pk_r],
                    Shape::new(&[seq, nv], f),
                ),
            )
        } else {
            (g_raw, b_raw)
        };
        let gate_g = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64],
            },
            vec![g_masked],
            Shape::new(&[1, seq, nv], f),
        );
        let beta = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64],
            },
            vec![b_masked],
            Shape::new(&[1, seq, nv], f),
        );

        let out_elems = seq * nv * n;
        let ckpt_elems = out_elems * n;
        let packed = g.add_node(
            Op::GatedDeltaNet {
                state_size: n,
                carry_state: true,
                gate_per_channel: false,
            },
            vec![q_rep, k_rep, v4, gate_g, beta, scan_st],
            Shape::new(&[out_elems + ckpt_elems], f),
        );
        let y_flat = g.add_node(
            Op::Narrow {
                axis: 0,
                start: 0,
                len: out_elems,
            },
            vec![packed],
            Shape::new(&[out_elems], f),
        );
        let y4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64, n as i64],
            },
            vec![y_flat],
            Shape::new(&[1, seq, nv, n], f),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![y4, norm_g, norm_zb],
            Shape::new(&[1, seq, nv, n], f),
        );
        let z4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64, n as i64],
            },
            vec![z_in],
            Shape::new(&[1, seq, nv, n], f),
        );
        let z_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![z4],
            Shape::new(&[1, seq, nv, n], f),
        );
        let gated = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, z_act],
            Shape::new(&[1, seq, nv, n], f),
        );
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![seq as i64, val_dim as i64],
            },
            vec![gated],
            Shape::new(&[seq, val_dim], f),
        );
        g.set_outputs(vec![flat, packed, padded]);

        let matches = rlx_metal::qwen4_prep::pure_ir_match(&g);
        assert_eq!(matches.gdn_lazy_fused3.len(), 1);
        assert!(matches.gdn_lazy_fused3[0].spec.save_checkpoints);
        assert_eq!(matches.gdn_lazy_fused3[0].spec.write_conv_mode, 2);
        assert_eq!(matches.gdn_gated_rms_norm.len(), 1);

        let x_v: Vec<f32> = (0..seq * conv_dim)
            .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let cin_v: Vec<f32> = (0..3 * conv_dim)
            .map(|i| (((i * 11 + 1) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let cw_v: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let a_v: Vec<f32> = (0..seq * nv)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let b_v: Vec<f32> = (0..seq * nv)
            .map(|i| (((i * 17 + 9) % 23) as f32 - 11.0) * 0.06)
            .collect();
        let z_v: Vec<f32> = (0..seq * val_dim)
            .map(|i| (((i * 19 + 4) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let ssm_a_v: Vec<f32> = (0..nv).map(|i| -0.08 * (i as f32 + 1.0)).collect();
        let dt_b_v: Vec<f32> = (0..nv).map(|i| 0.1 * (i as f32 - 1.5)).collect();
        let st_v: Vec<f32> = (0..nv * n * n)
            .map(|i| (((i * 3 + 1) % 53) as f32 - 26.0) * 0.004)
            .collect();
        let ng_v: Vec<f32> = (0..n).map(|i| 0.8 + (i as f32) * 0.002).collect();
        let zb_v = vec![0.0f32; n];
        let ones_v = vec![1.0f32; n];
        let inv_v = vec![1.0f32 / (n as f32).sqrt()];
        let pad_v: Vec<f32> = (0..seq).map(|t| if t < 5 { 1.0 } else { 0.0 }).collect();

        macro_rules! bind_params {
            ($c:expr) => {
                $c.set_param("conv_w", &cw_v);
                $c.set_param("ssm_a", &ssm_a_v);
                $c.set_param("dt_bias", &dt_b_v);
                $c.set_param("ssm_norm", &ng_v);
                $c.set_param("ssm_norm.zb", &zb_v);
                $c.set_param("l2_ones", &ones_v);
                $c.set_param("l2_zeros", &zb_v);
                $c.set_param("gdn.q_l2.inv_sqrt_n", &inv_v);
            };
        }
        let mut inputs_cpu: Vec<(&str, &[f32])> = vec![
            ("x", &x_v),
            ("conv_in", &cin_v),
            ("alpha", &a_v),
            ("beta", &b_v),
            ("z", &z_v),
            ("scan_state", &st_v),
        ];
        if with_pad {
            inputs_cpu.push(("pad_keep", &pad_v));
        }

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        bind_params!(c_cpu);
        let cpu = c_cpu.run(&inputs_cpu);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            bind_params!(c_met);
            let met = c_met.run(&inputs_cpu);

            for (idx, (name, tol)) in [
                ("gated_flat", 1e-4f32),
                ("packed_out_plus_ckpt", 1e-4f32),
                ("padded_conv", 1e-6f32),
            ]
            .iter()
            .enumerate()
            {
                assert_eq!(cpu[idx].len(), met[idx].len());
                let max_abs = cpu[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= *tol,
                    "with_pad={with_pad} icb={icb_flag} {name}: max_abs={max_abs} > tol={tol}"
                );
            }
        }
    }
}

#[test]
fn wave12a_gdn_gated_rms_norm_silu_and_sigmoid_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let f = DType::F32;
    let (nv, n) = (32usize, 128usize);
    let val_dim = nv * n;
    for seq in [8usize, 512usize] {
        for use_sigmoid in [false, true] {
            let mut g = Graph::new(&format!("gated_norm_{seq}_{use_sigmoid}"));
            let scan = g.input("scan", Shape::new(&[1, seq, nv, n], f));
            let z = g.input("z", Shape::new(&[seq, val_dim], f));
            let gamma = g.param("ssm_norm", Shape::new(&[n], f));
            let zb = g.param("ssm_norm.zb", Shape::new(&[n], f));
            let normed = g.add_node(
                Op::RmsNorm {
                    axis: -1,
                    eps: 1e-6,
                },
                vec![scan, gamma, zb],
                Shape::new(&[1, seq, nv, n], f),
            );
            let z4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, seq as i64, nv as i64, n as i64],
                },
                vec![z],
                Shape::new(&[1, seq, nv, n], f),
            );
            let act = g.add_node(
                Op::Activation(if use_sigmoid {
                    Activation::Sigmoid
                } else {
                    Activation::Silu
                }),
                vec![z4],
                Shape::new(&[1, seq, nv, n], f),
            );
            let mul = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![normed, act],
                Shape::new(&[1, seq, nv, n], f),
            );
            let flat = g.add_node(
                Op::Reshape {
                    new_shape: vec![seq as i64, val_dim as i64],
                },
                vec![mul],
                Shape::new(&[seq, val_dim], f),
            );
            g.set_outputs(vec![flat]);

            let s_v: Vec<f32> = (0..seq * val_dim)
                .map(|i| (((i * 11 + 5) % 67) as f32 - 33.0) * 0.05)
                .collect();
            let z_v: Vec<f32> = (0..seq * val_dim)
                .map(|i| (((i * 13 + 7) % 59) as f32 - 29.0) * 0.06)
                .collect();
            let g_v: Vec<f32> = (0..n).map(|i| 0.75 + (i as f32) * 0.004).collect();
            let zb_v = vec![0.0f32; n];

            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param("ssm_norm", &g_v);
            c_cpu.set_param("ssm_norm.zb", &zb_v);
            let cpu = c_cpu.run(&[("scan", &s_v), ("z", &z_v)]).remove(0);

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut c_met = Session::new(Device::Metal).compile(g.clone());
                c_met.set_param("ssm_norm", &g_v);
                c_met.set_param("ssm_norm.zb", &zb_v);
                let met = c_met.run(&[("scan", &s_v), ("z", &z_v)]).remove(0);
                let max_abs = cpu
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs < 1e-5,
                    "seq={seq} sigmoid={use_sigmoid} icb={icb_flag}: max_abs={max_abs}"
                );
            }
        }
    }
}

#[test]
fn wave12a_moe_iq4xs_gate_up_swiglu_and_down_route_reuse_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "1");
    let (m, k, inter, out_n, e) = (64usize, 2048usize, 512usize, 256usize, 256usize);
    let f = DType::F32;

    let synth_iq4xs = |rows_per_e: usize, cols: usize, seed: u32| -> Vec<u8> {
        let nb = cols / 256;
        let row_bytes = nb * 136;
        let mut out = vec![0u8; e * rows_per_e * row_bytes];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(seed).wrapping_add(17) & 0xff) as u8;
        }
        // Valid small f16 scales at start of each 136-byte superblock.
        for blk_idx in 0..(e * rows_per_e * nb) {
            let off = blk_idx * 136;
            let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
        }
        out
    };
    let synth_q4k = |rows_per_e: usize, cols: usize| -> Vec<u8> {
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let mut out = vec![0u8; e * rows_per_e * row_bytes];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(53).wrapping_add(29) & 0xff) as u8;
        }
        for blk_idx in 0..(e * rows_per_e * nb) {
            let off = blk_idx * 144;
            let d = half::f16::from_f32(0.003).to_le_bytes();
            let dmin = half::f16::from_f32(0.001).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
            out[off + 2] = dmin[0];
            out[off + 3] = dmin[1];
        }
        out
    };

    let wg = synth_iq4xs(inter, k, 37);
    let wu = synth_iq4xs(inter, k, 71);
    let wd = synth_q4k(out_n, inter);

    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.01)
        .collect();
    // Cover len=1 (10 experts), len=2 (10 experts), len=4 (3 experts), len=5 (1), and len=1 tail.
    let mut e_idx = Vec::with_capacity(m);
    for r in 0..m {
        let val = if r < 10 {
            r as f32
        } else if r < 30 {
            (20 + (r - 10) / 2) as f32
        } else if r < 42 {
            (40 + (r - 30) / 4) as f32
        } else if r < 47 {
            50.0f32
        } else {
            (60 + r) as f32
        };
        e_idx.push(val);
    }

    let mut g = Graph::new("wave12a_moe_gate_up_swiglu");
    let x_in = g.input("x", Shape::new(&[m, k], f));
    let e_in = g.input("e", Shape::new(&[m], f));
    let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
    let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
    let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));

    let gate = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![x_in, wg_p, e_in],
        Shape::new(&[m, inter], f),
    );
    let up = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![x_in, wu_p, e_in],
        Shape::new(&[m, inter], f),
    );
    let silu = g.add_node(
        Op::Activation(Activation::Silu),
        vec![gate],
        Shape::new(&[m, inter], f),
    );
    let act = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![silu, up],
        Shape::new(&[m, inter], f),
    );
    let down = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![act, wd_p, e_in],
        Shape::new(&[m, out_n], f),
    );
    g.set_outputs(vec![act, down]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param_typed("wg", &wg, DType::U8);
    c_cpu.set_param_typed("wu", &wu, DType::U8);
    c_cpu.set_param_typed("wd", &wd, DType::U8);
    let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);

    let mut direct_out: Option<Vec<Vec<f32>>> = None;
    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        c_met.set_param_typed("wg", &wg, DType::U8);
        c_met.set_param_typed("wu", &wu, DType::U8);
        c_met.set_param_typed("wd", &wd, DType::U8);
        let met = c_met.run(&[("x", &x), ("e", &e_idx)]);

        for idx in 0..2 {
            let peak = cpu[idx].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 1e-3 * (1.0 + peak);
            let max_abs = cpu[idx]
                .iter()
                .zip(&met[idx])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "out[{idx}] icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
        if let Some(ref dir) = direct_out {
            for idx in 0..2 {
                let d_abs = dir[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(d_abs, 0.0, "out[{idx}] icb vs direct d_abs={d_abs}");
            }
        } else {
            direct_out = Some(met);
        }
    }
}

#[test]
fn wave26_moe_iq4xs_2col_and_q4k_down_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "1");
    let f = DType::F32;

    let synth_iq4xs = |e: usize, rows_per_e: usize, cols: usize, seed: u32| -> Vec<u8> {
        let nb = cols / 256;
        let row_bytes = nb * 136;
        let mut out = vec![0u8; e * rows_per_e * row_bytes];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(seed).wrapping_add(17) & 0xff) as u8;
        }
        for blk_idx in 0..(e * rows_per_e * nb) {
            let off = blk_idx * 136;
            let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
        }
        out
    };
    let synth_q4k = |e: usize, rows_per_e: usize, cols: usize| -> Vec<u8> {
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let mut out = vec![0u8; e * rows_per_e * row_bytes];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(53).wrapping_add(29) & 0xff) as u8;
        }
        for blk_idx in 0..(e * rows_per_e * nb) {
            let off = blk_idx * 144;
            let d = half::f16::from_f32(0.003).to_le_bytes();
            let dmin = half::f16::from_f32(0.001).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
            out[off + 2] = dmin[0];
            out[off + 3] = dmin[1];
        }
        out
    };

    // Case A: Qwen4 exact k=2048 -> inter=512 (IQ4_XS) -> out_n=2049 odd tail (Q4_K nb=2),
    // m=64 covering len=1, 2, 3, 5, 8 (valid experts 0..e for CPU + Metal parity).
    {
        let (m, k, inter, out_n, e) = (64usize, 2048usize, 512usize, 2049usize, 64usize);
        let wg = synth_iq4xs(e, inter, k, 37);
        let wu = synth_iq4xs(e, inter, k, 71);
        let wd = synth_q4k(e, out_n, inter);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        // Multiplicities:
        // r=0..3   -> 0,1,2,3 (len=1 each)
        // r=4..9   -> 10,11,12 (len=2 each)
        // r=10..15 -> 20,21 (len=3 each)
        // r=16..25 -> 30,31 (len=5 each)
        // r=26..49 -> 40,41,42 (len=8 each)
        // r=50..53 -> 45,46,47,48 (len=1 each)
        // r=54..63 -> 50..59 (len=1 each)
        let mut e_idx = Vec::with_capacity(m);
        for r in 0..m {
            let val = if r < 4 {
                r as f32
            } else if r < 10 {
                (10 + (r - 4) / 2) as f32
            } else if r < 16 {
                (20 + (r - 10) / 3) as f32
            } else if r < 26 {
                (30 + (r - 16) / 5) as f32
            } else if r < 50 {
                (40 + (r - 26) / 8) as f32
            } else if r < 54 {
                (45 + (r - 50)) as f32
            } else {
                (50 + (r - 54)) as f32
            };
            e_idx.push(val);
        }

        let mut g = Graph::new("wave26_case_a_moe_gate_up_swiglu_and_q4k_down");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));

        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m, inter], f),
        );
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![act, wd_p, e_in],
            Shape::new(&[m, out_n], f),
        );
        g.set_outputs(vec![act, down]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wu", &wu, DType::U8);
        c_cpu.set_param_typed("wd", &wd, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);

        let mut direct_out: Option<Vec<Vec<f32>>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            c_met.set_param_typed("wd", &wd, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);

            for idx in 0..2 {
                let peak = cpu[idx].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 1e-3 * (1.0 + peak);
                let max_abs = cpu[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= tol,
                    "case A out[{idx}] icb={icb_flag}: max_abs={max_abs} > tol={tol}"
                );
            }
            if let Some(ref dir) = direct_out {
                for idx in 0..2 {
                    let d_abs = dir[idx]
                        .iter()
                        .zip(&met[idx])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert_eq!(d_abs, 0.0, "case A out[{idx}] icb vs direct d_abs={d_abs}");
                }
            } else {
                direct_out = Some(met);
            }
        }
    }

    // Case B: odd inter=513 on iq4_xs_mm_grouped_gate_up_swiglu_m8_sg alone,
    // m=32 covering len=1, 2, 4, 7 (valid experts 0..e for CPU + Metal parity).
    {
        let (m, k, inter, e) = (32usize, 512usize, 513usize, 32usize);
        let wg = synth_iq4xs(e, inter, k, 41);
        let wu = synth_iq4xs(e, inter, k, 83);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.015)
            .collect();
        // len=1 (0..2 -> e=0,1,2), len=2 (3..6 -> e=3,4), len=4 (7..14 -> e=5,6),
        // len=7 (15..28 -> e=7,8), len=3 (29..31 -> e=9).
        let mut e_idx = Vec::with_capacity(m);
        for r in 0..m {
            let val = if r < 3 {
                r as f32
            } else if r < 7 {
                (3 + (r - 3) / 2) as f32
            } else if r < 15 {
                (5 + (r - 7) / 4) as f32
            } else if r < 29 {
                (7 + (r - 15) / 7) as f32
            } else {
                9.0f32
            };
            e_idx.push(val);
        }

        let mut g = Graph::new("wave26_case_b_odd_inter_iq4xs_gate_up_swiglu");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m, inter], f),
        );
        g.set_outputs(vec![act]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wu", &wu, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);

        let mut direct_out: Option<Vec<f32>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);

            let peak = cpu[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 1e-3 * (1.0 + peak);
            let max_abs = cpu[0]
                .iter()
                .zip(&met[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "case B icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
            if let Some(ref dir) = direct_out {
                let d_abs = dir
                    .iter()
                    .zip(&met[0])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(d_abs, 0.0, "case B icb vs direct d_abs={d_abs}");
            } else {
                direct_out = Some(met.into_iter().next().unwrap());
            }
        }
    }

    // Case C: Metal sentinel expert >= num_experts zeroes destination safely (direct vs ICB).
    {
        let (m, k, inter, e) = (16usize, 512usize, 513usize, 16usize);
        let wg = synth_iq4xs(e, inter, k, 13);
        let wu = synth_iq4xs(e, inter, k, 29);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 5) % 89) as f32 - 44.0) * 0.01)
            .collect();
        // Rows 0..11 valid experts, rows 12..15 sentinel e + 3 (out of range).
        let e_idx: Vec<f32> = (0..m)
            .map(|r| if r < 12 { (r % 4) as f32 } else { (e + 3) as f32 })
            .collect();

        let mut g = Graph::new("wave26_case_c_sentinel_iq4xs_gate_up_swiglu");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m, inter], f),
        );
        g.set_outputs(vec![act]);

        let mut direct_out: Option<Vec<f32>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);
            for r in 12..m {
                for c in 0..inter {
                    let v = met[0][r * inter + c];
                    assert_eq!(v, 0.0, "case C sentinel row={r} col={c} icb={icb_flag}: {v}");
                }
            }
            if let Some(ref dir) = direct_out {
                let d_abs = dir
                    .iter()
                    .zip(&met[0])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(d_abs, 0.0, "case C icb vs direct d_abs={d_abs}");
            } else {
                direct_out = Some(met.into_iter().next().unwrap());
            }
        }
    }
}

#[test]
fn wave27_copy_gpu_handles_blit_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    // 32K F32 elements = 128 KiB (>= 64 KiB threshold -> Metal BlitCommandEncoder path).
    let n = 32usize * 1024;
    let pattern: Vec<f32> = (0..n)
        .map(|i| (((i * 37 + 13) % 1009) as f32 - 500.0) * 0.0025)
        .collect();
    let delta: Vec<f32> = (0..n).map(|i| ((i % 19) as f32) * 0.01).collect();

    let build = || {
        let mut g = Graph::new("wave27_blit_handle_parity");
        let h = g.input("h", Shape::new(&[n], DType::F32));
        let x = g.input("x", Shape::new(&[n], DType::F32));
        let y = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![h, x],
            Shape::new(&[n], DType::F32),
        );
        g.set_outputs(vec![y]);
        Session::new(Device::Metal).compile(g)
    };

    let mut src = build();
    assert!(src.bind_gpu_handle("h", &pattern));

    let mut dst = build();
    assert!(dst.copy_gpu_handles_from(&src, &["h"]));
    let readback = dst.read_gpu_handle("h").expect("resident handle readback");
    assert_eq!(readback, pattern, "GPU blit readback must be bitwise identical");

    let out = dst.run(&[("x", &delta)]);
    let expected: Vec<f32> = pattern.iter().zip(&delta).map(|(a, b)| a + b).collect();
    assert_eq!(out[0], expected, "compute after GPU blit must match bitwise");
}

#[test]
fn wave37c_copy_gpu_handles_capped_from_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    for &(n, cap_elems) in &[(1024usize, 256usize), (32 * 1024usize, 8192usize)] {
        let src_h1: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
        let src_h2: Vec<f32> = (0..n).map(|i| (i as f32) + 1000.0).collect();
        let dst_seed: Vec<f32> = vec![-7.0; n];

        let build = || {
            let mut g = Graph::new("wave37c_capped_handle_parity");
            let h1 = g.input("h1", Shape::new(&[n], DType::F32));
            let h2 = g.input("h2", Shape::new(&[n], DType::F32));
            let y = g.add_node(
                Op::Binary(BinaryOp::Add),
                vec![h1, h2],
                Shape::new(&[n], DType::F32),
            );
            g.set_outputs(vec![y]);
            Session::new(Device::Metal).compile(g)
        };

        let mut src = build();
        assert!(src.bind_gpu_handle("h1", &src_h1));
        assert!(src.bind_gpu_handle("h2", &src_h2));

        let mut dst = build();
        assert!(dst.bind_gpu_handle("h1", &dst_seed));
        assert!(dst.bind_gpu_handle("h2", &dst_seed));

        let cap_bytes = cap_elems * std::mem::size_of::<f32>();
        assert!(dst.copy_gpu_handles_capped_from(&src, &[("h1", cap_bytes), ("h2", 0)]));

        let rb1 = dst.read_gpu_handle("h1").expect("h1 readback");
        let rb2 = dst.read_gpu_handle("h2").expect("h2 readback");
        assert_eq!(&rb1[..cap_elems], &src_h1[..cap_elems]);
        assert_eq!(&rb1[cap_elems..], &dst_seed[cap_elems..]);
        assert_eq!(rb2, dst_seed, "0-byte capped handle must stay untouched");
    }
}

#[test]
fn wave12b_gqa_block_attn_drafter_and_verify_bias_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    // Case 1: Drafter MaskKind::Custom with split_k > 1 (past_sk=1016, blk_sk=8 -> total=1024, nh=16, nkv=2, hd=128)
    {
        let (b, sq, nh, nkv, hd) = (1usize, 8usize, 16usize, 2usize, 128usize);
        let (past_sk, blk_sk) = (1016usize, 8usize);
        let total = past_sk + blk_sk;
        let factor = nh / nkv;
        let f = DType::F32;

        let q: Vec<f32> = (0..b * sq * nh * hd)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let pk: Vec<f32> = (0..b * past_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.019).cos() * 0.35)
            .collect();
        let bk: Vec<f32> = (0..b * blk_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.029).sin() * 0.35)
            .collect();
        let pv: Vec<f32> = (0..b * past_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.45)
            .collect();
        let bv: Vec<f32> = (0..b * blk_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.031).cos() * 0.45)
            .collect();
        let mask: Vec<f32> = (0..total)
            .map(|i| if i < 900 || i >= 1016 { 1.0 } else { 0.0 })
            .collect();

        let mut g = Graph::new("wave12b_drafter_gqa_block_custom");
        let qn = g.input("q", Shape::new(&[b, sq, nh * hd], f));
        let pkn = g.input("pk", Shape::new(&[b, past_sk, nkv * hd], f));
        let bkn = g.input("bk", Shape::new(&[b, blk_sk, nkv * hd], f));
        let pvn = g.input("pv", Shape::new(&[b, past_sk, nkv * hd], f));
        let bvn = g.input("bv", Shape::new(&[b, blk_sk, nkv * hd], f));
        let mn = g.input("m", Shape::new(&[b, total], f));

        let k_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pkn, bkn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let v_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pvn, bvn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let rep = |gr: &mut Graph, src: NodeId| {
            let r1 = gr.add_node(
                Op::Reshape {
                    new_shape: vec![b as i64, total as i64, nkv as i64, 1, hd as i64],
                },
                vec![src],
                Shape::new(&[b, total, nkv, 1, hd], f),
            );
            let ex = gr.add_node(
                Op::Expand {
                    target_shape: vec![
                        b as i64,
                        total as i64,
                        nkv as i64,
                        factor as i64,
                        hd as i64,
                    ],
                },
                vec![r1],
                Shape::new(&[b, total, nkv, factor, hd], f),
            );
            gr.add_node(
                Op::Reshape {
                    new_shape: vec![b as i64, total as i64, (nh * hd) as i64],
                },
                vec![ex],
                Shape::new(&[b, total, nh * hd], f),
            )
        };
        let k_rep = rep(&mut g, k_all);
        let v_rep = rep(&mut g, v_all);
        let out = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, k_rep, v_rep, mn],
            Shape::new(&[b, sq, nh * hd], f),
        );
        g.set_outputs(vec![out]);

        let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        let cpu = c_cpu
            .run(&[
                ("q", &q),
                ("pk", &pk),
                ("bk", &bk),
                ("pv", &pv),
                ("bv", &bv),
                ("m", &mask),
            ])
            .remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            let met = c_met
                .run(&[
                    ("q", &q),
                    ("pk", &pk),
                    ("bk", &bk),
                    ("pv", &pv),
                    ("bv", &bv),
                    ("m", &mask),
                ])
                .remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-4,
                "drafter gqa_block_attn icb={icb_flag}: max_abs={max_abs}"
            );
        }
    }

    // Case 2: Verify MaskKind::Bias + Expand + Concat(axis=2) repeat_kv with split_k > 1
    {
        let _bias = rlx_ir::env::scoped("RLX_METAL_GQA_BLOCK_BIAS", "1");
        let (b, sq, nh, nkv, hd) = (1usize, 8usize, 16usize, 2usize, 256usize);
        let (past_sk, blk_sk) = (1016usize, 8usize);
        let total = past_sk + blk_sk;
        let factor = nh / nkv;
        let f = DType::F32;

        let q: Vec<f32> = (0..b * sq * nh * hd)
            .map(|i| ((i as f32) * 0.011).cos() * 0.35)
            .collect();
        let pk: Vec<f32> = (0..b * past_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.021).sin() * 0.35)
            .collect();
        let bk: Vec<f32> = (0..b * blk_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.027).cos() * 0.35)
            .collect();
        let pv: Vec<f32> = (0..b * past_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.015).cos() * 0.45)
            .collect();
        let bv: Vec<f32> = (0..b * blk_sk * nkv * hd)
            .map(|i| ((i as f32) * 0.033).sin() * 0.45)
            .collect();
        let mut mask = vec![-1e9f32; sq * total];
        for qi in 0..sq {
            for ki in 0..=(past_sk + qi) {
                if ki < 600 || ki >= 900 {
                    mask[qi * total + ki] = 0.0;
                }
            }
        }

        let mut g = Graph::new("wave12b_verify_gqa_block_bias");
        let qn = g.input("q", Shape::new(&[b, sq, nh * hd], f));
        let pkn = g.input("pk", Shape::new(&[b, past_sk, nkv * hd], f));
        let bkn = g.input("bk", Shape::new(&[b, blk_sk, nkv * hd], f));
        let pvn = g.input("pv", Shape::new(&[b, past_sk, nkv * hd], f));
        let bvn = g.input("bv", Shape::new(&[b, blk_sk, nkv * hd], f));
        let mn = g.input("m", Shape::new(&[b, 1, sq, total], f));

        let k_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pkn, bkn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let v_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pvn, bvn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let rep_concat = |gr: &mut Graph, src: NodeId| {
            let mut parts = Vec::with_capacity(nh);
            for h in 0..nkv {
                let slice = gr.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: h * hd,
                        len: hd,
                    },
                    vec![src],
                    Shape::new(&[b, total, hd], f),
                );
                for _ in 0..factor {
                    parts.push(slice);
                }
            }
            gr.add_node(
                Op::Concat { axis: 2 },
                parts,
                Shape::new(&[b, total, nh * hd], f),
            )
        };
        let k_rep = rep_concat(&mut g, k_all);
        let v_rep = rep_concat(&mut g, v_all);
        let m_exp = g.add_node(
            Op::Expand {
                target_shape: vec![b as i64, nh as i64, sq as i64, total as i64],
            },
            vec![mn],
            Shape::new(&[b, nh, sq, total], f),
        );
        let out = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Bias,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, k_rep, v_rep, m_exp],
            Shape::new(&[b, sq, nh * hd], f),
        );
        g.set_outputs(vec![out]);

        let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        let cpu = c_cpu
            .run(&[
                ("q", &q),
                ("pk", &pk),
                ("bk", &bk),
                ("pv", &pv),
                ("bv", &bv),
                ("m", &mask),
            ])
            .remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            let met = c_met
                .run(&[
                    ("q", &q),
                    ("pk", &pk),
                    ("bk", &bk),
                    ("pv", &pv),
                    ("bv", &bv),
                    ("m", &mask),
                ])
                .remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-4,
                "verify gqa_block_attn Bias icb={icb_flag}: max_abs={max_abs}"
            );
        }
    }
}

#[test]
fn wave12b_bf16_shadow_f32w_matmul_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _shadow = rlx_ir::env::scoped("RLX_ENABLE_BF16_SHADOW", "1");
    let (m, k, n) = (4usize, 512usize, 512usize);
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 19) % 101) as f32 - 50.0) * 0.01)
        .collect();
    // Exact BF16-rounded F32 weights (low 16 mantissa bits all zero).
    let w_bf16_exact: Vec<f32> = (0..k * n)
        .map(|i| {
            let raw = (((i * 29) % 131) as f32 - 65.0) * 0.02;
            f32::from_bits(raw.to_bits() & 0xFFFF_0000)
        })
        .collect();
    // Non-BF16 F32 weights (low 16 bits non-zero): must stay F32 after re-bind.
    let w_full_f32: Vec<f32> = (0..k * n)
        .map(|i| (((i * 23) % 131) as f32 - 65.0) * 0.02 + 1.234567e-4)
        .collect();

    let mut g = Graph::new("wave12b_bf16_shadow_sgemm");
    let xin = g.input("x", Shape::new(&[m, k], DType::F32));
    let wp = g.param("w", Shape::new(&[k, n], DType::F32));
    // Chain two matmuls so ICB MIN_ICB_RUN=2 compiles a segment.
    let y1 = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
    let y2 = g.add_node(Op::MatMul, vec![y1, wp], Shape::new(&[m, n], DType::F32));
    g.set_outputs(vec![y2]);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("w", &w_bf16_exact);
        let cpu_bf16 = c_cpu.run(&[("x", &x)]).remove(0);

        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        c_met.set_param("w", &w_bf16_exact);
        let met_bf16 = c_met.run(&[("x", &x)]).remove(0);
        let peak_bf16 = cpu_bf16.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol_bf16 = 1e-4 * (1.0 + peak_bf16);
        let max_abs_bf16 = cpu_bf16
            .iter()
            .zip(&met_bf16)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_bf16 <= tol_bf16,
            "bf16_shadow exact bf16w icb={icb_flag}: max_abs={max_abs_bf16} > tol={tol_bf16} (peak={peak_bf16})"
        );

        // Re-bind with non-BF16 F32 weights -> invalidates shadow and falls back cleanly.
        c_cpu.set_param("w", &w_full_f32);
        let cpu_f32 = c_cpu.run(&[("x", &x)]).remove(0);
        c_met.set_param("w", &w_full_f32);
        let met_f32 = c_met.run(&[("x", &x)]).remove(0);
        let peak_f32 = cpu_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol_f32 = 1e-4 * (1.0 + peak_f32);
        let max_abs_f32 = cpu_f32
            .iter()
            .zip(&met_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_f32 <= tol_f32,
            "bf16_shadow fallback f32w icb={icb_flag}: max_abs={max_abs_f32} > tol={tol_f32} (peak={peak_f32})"
        );
    }
}

#[test]
fn wave12b_topk_small_k_split_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _split = rlx_ir::env::scoped("RLX_METAL_TOPK_SPLIT", "1");
    for &(rows, dim, top_k) in &[(8usize, 151_936usize, 8usize), (4usize, 4099usize, 5usize)] {
        let mut x: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 41) % 1009) as f32) * 0.001 - 0.5)
            .collect();
        // Inject exact ties across splits on rows 0 and 1: lower index must win.
        x[77] = 19.25;
        x[dim / 2 + 13] = 19.25;
        x[dim - 9] = 19.25;
        x[dim + 5000] = 22.5;
        x[dim + 31] = 22.5;

        let mut g = Graph::new(&format!("wave12b_topk_split_{rows}_{dim}_{top_k}"));
        let xin = g.input("x", Shape::new(&[1, rows, dim], DType::F32));
        let y = g.add_node(
            Op::TopK { k: top_k },
            vec![xin],
            Shape::new(&[1, rows, top_k], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        let cpu = c_cpu.run(&[("x", &x)]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            let met = c_met.run(&[("x", &x)]).remove(0);
            assert_eq!(
                cpu, met,
                "topk_small_k_split rows={rows} dim={dim} k={top_k} icb={icb_flag}"
            );
        }
    }
}

#[test]
fn wave12b_llada2_gate_fused_softmax_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    register_gate_for_test();
    let _fuse = rlx_ir::env::scoped("RLX_METAL_FUSE_GATE_SOFTMAX", "1");

    let (rows, num_experts, top_k) = (8usize, 256usize, 8usize);
    let logits: Vec<f32> = (0..rows * num_experts)
        .map(|i| (((i * 37) % 197) as f32 - 98.0) * 0.05)
        .collect();

    let mut g = Graph::new("wave12b_llada2_fused_softmax");
    let lin = g.input("logits", Shape::new(&[rows, num_experts], DType::F32));
    let soft = g.add_node(
        Op::Softmax { axis: -1 },
        vec![lin],
        Shape::new(&[rows, num_experts], DType::F32),
    );
    let attrs = gate_attrs(1, 1, top_k as u32, 1.0, num_experts as u32);
    let gate = g.add_node(
        Op::Custom {
            name: GATE_OP_NAME.to_string(),
            num_inputs: 2,
            attrs,
        },
        vec![soft, soft],
        Shape::new(&[rows, top_k * 2], DType::F32),
    );
    g.set_outputs(vec![gate]);

    let lowered = rlx_metal::qwen4_prep::lower_qwen4_pure_ir(g.clone());
    assert!(
        !lowered
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::Softmax { .. })),
        "expected Softmax to be eliminated into llada2.group_limited_gate"
    );

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    let cpu = c_cpu.run(&[("logits", &logits)]).remove(0);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        let met = c_met.run(&[("logits", &logits)]).remove(0);
        let max_abs = cpu
            .iter()
            .zip(&met)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-5,
            "llada2_gate fused softmax icb={icb_flag}: max_abs={max_abs}"
        );
    }
}

#[test]
fn wave12c_gqa_block_attn_splitk_d128_zero_spill_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
    let _bias = rlx_ir::env::scoped("RLX_METAL_GQA_BLOCK_BIAS", "1");
    let (b, sq, nh, nkv, hd) = (1usize, 8usize, 16usize, 2usize, 128usize);
    let (past_sk, blk_sk) = (1536usize, 8usize);
    let total = past_sk + blk_sk;
    let factor = nh / nkv;
    let f = DType::F32;

    let q: Vec<f32> = (0..b * sq * nh * hd)
        .map(|i| ((i as f32) * 0.013).sin() * 0.35)
        .collect();
    let pk: Vec<f32> = (0..b * past_sk * nkv * hd)
        .map(|i| ((i as f32) * 0.019).cos() * 0.35)
        .collect();
    let bk: Vec<f32> = (0..b * blk_sk * nkv * hd)
        .map(|i| ((i as f32) * 0.029).sin() * 0.35)
        .collect();
    let pv: Vec<f32> = (0..b * past_sk * nkv * hd)
        .map(|i| ((i as f32) * 0.017).sin() * 0.45)
        .collect();
    let bv: Vec<f32> = (0..b * blk_sk * nkv * hd)
        .map(|i| ((i as f32) * 0.031).cos() * 0.45)
        .collect();

    for mask_kind in [MaskKind::Custom, MaskKind::Bias] {
        let mut g = Graph::new("wave12c_d128_splitk");
        let qn = g.input("q", Shape::new(&[b, sq, nh * hd], f));
        let pkn = g.input("pk", Shape::new(&[b, past_sk, nkv * hd], f));
        let bkn = g.input("bk", Shape::new(&[b, blk_sk, nkv * hd], f));
        let pvn = g.input("pv", Shape::new(&[b, past_sk, nkv * hd], f));
        let bvn = g.input("bv", Shape::new(&[b, blk_sk, nkv * hd], f));
        let k_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pkn, bkn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let v_all = g.add_node(
            Op::Concat { axis: 1 },
            vec![pvn, bvn],
            Shape::new(&[b, total, nkv * hd], f),
        );
        let rep = |gr: &mut Graph, src: NodeId| {
            let r1 = gr.add_node(
                Op::Reshape {
                    new_shape: vec![b as i64, total as i64, nkv as i64, 1, hd as i64],
                },
                vec![src],
                Shape::new(&[b, total, nkv, 1, hd], f),
            );
            let ex = gr.add_node(
                Op::Expand {
                    target_shape: vec![
                        b as i64,
                        total as i64,
                        nkv as i64,
                        factor as i64,
                        hd as i64,
                    ],
                },
                vec![r1],
                Shape::new(&[b, total, nkv, factor, hd], f),
            );
            gr.add_node(
                Op::Reshape {
                    new_shape: vec![b as i64, total as i64, (nh * hd) as i64],
                },
                vec![ex],
                Shape::new(&[b, total, nh * hd], f),
            )
        };
        let k_rep = rep(&mut g, k_all);
        let v_rep = rep(&mut g, v_all);

        let (mn_exp, mask_vec): (NodeId, Vec<f32>) = match mask_kind {
            MaskKind::Custom => {
                let mn = g.input("m", Shape::new(&[b, total], f));
                let mv: Vec<f32> = (0..total)
                    .map(|i| if i < 1200 || i >= 1536 { 1.0 } else { 0.0 })
                    .collect();
                (mn, mv)
            }
            MaskKind::Bias => {
                let mn = g.input("m", Shape::new(&[b, 1, sq, total], f));
                let mexp = g.add_node(
                    Op::Expand {
                        target_shape: vec![b as i64, nh as i64, sq as i64, total as i64],
                    },
                    vec![mn],
                    Shape::new(&[b, nh, sq, total], f),
                );
                let mut mv = vec![-1e9f32; sq * total];
                for qi in 0..sq {
                    for ki in 0..=(past_sk + qi) {
                        if ki < 1100 || ki >= 1500 {
                            mv[qi * total + ki] = 0.0;
                        }
                    }
                }
                (mexp, mv)
            }
            _ => unreachable!(),
        };

        let out = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, k_rep, v_rep, mn_exp],
            Shape::new(&[b, sq, nh * hd], f),
        );
        g.set_outputs(vec![out]);

        let cpu = Session::new(Device::Cpu)
            .compile(g.clone())
            .run(&[
                ("q", &q),
                ("pk", &pk),
                ("bk", &bk),
                ("pv", &pv),
                ("bv", &bv),
                ("m", &mask_vec),
            ])
            .remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let met = Session::new(Device::Metal)
                .compile(g.clone())
                .run(&[
                    ("q", &q),
                    ("pk", &pk),
                    ("bk", &bk),
                    ("pv", &pv),
                    ("bv", &bv),
                    ("m", &mask_vec),
                ])
                .remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-4,
                "d128 splitk {mask_kind:?} icb={icb_flag}: max_abs={max_abs}"
            );
        }
    }
}

#[test]
fn wave12c_f16_mma_shadow_m8_and_m9_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
    for &(m, k, n) in &[
        (8usize, 2048usize, 2048usize),
        (9usize, 2048usize, 256usize),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let w_bf16_exact: Vec<f32> = (0..k * n)
            .map(|i| {
                let raw = (((i * 29) % 131) as f32 - 65.0) * 0.015;
                let b = raw.to_bits() & 0xFFFF_0000;
                let v = f32::from_bits(b);
                if v.abs() < 1e-4 { 0.0 } else { v }
            })
            .collect();
        let w_full_f32: Vec<f32> = (0..k * n)
            .map(|i| (((i * 23) % 131) as f32 - 65.0) * 0.015 + 1.234567e-4)
            .collect();

        let mut g = Graph::new(&format!("wave12c_f16_mma_{m}_{k}_{n}"));
        let xin = g.input("x", Shape::new(&[m, k], DType::F32));
        let wp = g.param("w", Shape::new(&[k, n], DType::F32));
        let y1 = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
        let w2_bf16_exact: Vec<f32> = (0..n * n)
            .map(|i| {
                let raw = (((i * 17) % 109) as f32 - 54.0) * 0.012;
                let b = raw.to_bits() & 0xFFFF_0000;
                let v = f32::from_bits(b);
                if v.abs() < 1e-4 { 0.0 } else { v }
            })
            .collect();
        let y = if n == k {
            g.add_node(Op::MatMul, vec![y1, wp], Shape::new(&[m, n], DType::F32))
        } else {
            let wp2 = g.param("w2", Shape::new(&[n, n], DType::F32));
            g.add_node(Op::MatMul, vec![y1, wp2], Shape::new(&[m, n], DType::F32))
        };
        g.set_outputs(vec![y]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param("w", &w_bf16_exact);
            if n != k {
                c_cpu.set_param("w2", &w2_bf16_exact);
            }
            let cpu_16 = c_cpu.run(&[("x", &x)]).remove(0);

            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("w", &w_bf16_exact);
            if n != k {
                c_met.set_param("w2", &w2_bf16_exact);
            }
            let met_16 = c_met.run(&[("x", &x)]).remove(0);
            let peak_16 = cpu_16.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol_16 = 2e-3 * (1.0 + peak_16);
            let max_abs_16 = cpu_16
                .iter()
                .zip(&met_16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_16 <= tol_16,
                "f16_mma_shadow m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs_16} > tol={tol_16}"
            );

            // Re-bind with non-BF16 F32 weights -> invalidates F16 shadow and runs exact F32.
            c_cpu.set_param("w", &w_full_f32);
            let cpu_32 = c_cpu.run(&[("x", &x)]).remove(0);
            c_met.set_param("w", &w_full_f32);
            let met_32 = c_met.run(&[("x", &x)]).remove(0);
            let peak_32 = cpu_32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol_32 = 1e-3 * (1.0 + peak_32);
            let max_abs_32 = cpu_32
                .iter()
                .zip(&met_32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_32 <= tol_32,
                "f16_mma_shadow fallback m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs_32} > tol={tol_32}"
            );
        }
    }
}

#[test]
fn wave12c_unwrap_attention_repeat_kv_verify_and_prefill_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
    let f = DType::F32;

    // Case 1: Verify (sq=8, sk=1024, nh=16, nkv=2, hd=256, MaskKind::Bias)
    // Case 2: Prefill (sq=32, sk=128, nh=16, nkv=2, hd=256, MaskKind::Causal)
    for &(label, sq, sk, is_bias) in &[
        ("verify", 8usize, 1024usize, true),
        ("prefill", 32usize, 128usize, false),
    ] {
        let (b, nh, nkv, hd) = (1usize, 16usize, 2usize, 256usize);
        let factor = nh / nkv;
        let q: Vec<f32> = (0..b * sq * nh * hd)
            .map(|i| ((i as f32) * 0.011).sin() * 0.35)
            .collect();
        let k: Vec<f32> = (0..b * sk * nkv * hd)
            .map(|i| ((i as f32) * 0.017).cos() * 0.35)
            .collect();
        let v: Vec<f32> = (0..b * sk * nkv * hd)
            .map(|i| ((i as f32) * 0.023).sin() * 0.45)
            .collect();

        let mut g = Graph::new(&format!("wave12c_unwrap_rk_{label}"));
        let qn = g.input("q", Shape::new(&[b, sq, nh * hd], f));
        let kn = g.input("k", Shape::new(&[b, sk, nkv * hd], f));
        let vn = g.input("v", Shape::new(&[b, sk, nkv * hd], f));
        let rep_concat = |gr: &mut Graph, src: NodeId| {
            let mut parts = Vec::with_capacity(nh);
            for h in 0..nkv {
                let s = gr.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: h * hd,
                        len: hd,
                    },
                    vec![src],
                    Shape::new(&[b, sk, hd], f),
                );
                for _ in 0..factor {
                    parts.push(s);
                }
            }
            gr.add_node(
                Op::Concat { axis: 2 },
                parts,
                Shape::new(&[b, sk, nh * hd], f),
            )
        };
        let k_rep = rep_concat(&mut g, kn);
        let v_rep = rep_concat(&mut g, vn);

        let mut mask_vec = Vec::new();
        let (inputs, mask_kind) = if is_bias {
            let mn = g.input("m", Shape::new(&[b, 1, sq, sk], f));
            let mexp = g.add_node(
                Op::Expand {
                    target_shape: vec![b as i64, nh as i64, sq as i64, sk as i64],
                },
                vec![mn],
                Shape::new(&[b, nh, sq, sk], f),
            );
            mask_vec = vec![-1e9f32; sq * sk];
            for qi in 0..sq {
                for ki in 0..=(sk - sq + qi) {
                    if ki < 700 || ki >= 950 {
                        mask_vec[qi * sk + ki] = 0.0;
                    }
                }
            }
            (vec![qn, k_rep, v_rep, mexp], MaskKind::Bias)
        } else {
            (vec![qn, k_rep, v_rep], MaskKind::Causal)
        };
        let out = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind,
                score_scale: None,
                attn_logit_softcap: None,
            },
            inputs,
            Shape::new(&[b, sq, nh * hd], f),
        );
        g.set_outputs(vec![out]);

        let cpu = if is_bias {
            Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_vec)])
                .remove(0)
        } else {
            Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v)])
                .remove(0)
        };
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 3e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let met = if is_bias {
                Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_vec)])
                    .remove(0)
            } else {
                Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v)])
                    .remove(0)
            };
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "unwrap_rk {label} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
            );
        }
    }
}

#[test]
fn wave12d_sgemm_m8_n257_coal_splitk_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _coal = rlx_ir::env::scoped("RLX_METAL_SGEMM_M16_COAL", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    for &(m, k, n) in &[(2usize, 2048usize, 257usize), (8usize, 2048usize, 257usize)] {
        // Non-BF16-exact weights (like router gate) keep F32 precision, routing through coalesced split-K.
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.00731).cos() * 0.3 + 1e-4 * ((i % 13) as f32))
            .collect();

        let mut g = Graph::new(&format!("wave12d_sgemm_coal_{m}_{k}_{n}"));
        let a_in = g.input("a", Shape::new(&[m, k], DType::F32));
        let a_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![a_in],
            Shape::new(&[m, k], DType::F32),
        );
        let b_p = g.param("b", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(
            Op::MatMul,
            vec![a_act, b_p],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("b", &b);
        let cpu = c_cpu.run(&[("a", a.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param("b", &b);
            let metal = c_metal.run(&[("a", a.as_slice())]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1e-4,
                "wave12d_sgemm_coal m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs}"
            );
        }
    }
}

#[test]
fn wave12d_hc_combine_rms_norm_mix_m8_tiled_smem_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (hc, d) = (4usize, 2048usize);
    let gamma_vals: Vec<f32> = (0..hc * d)
        .map(|i| 0.8 + 0.4 * ((i as f32) * 0.003).sin())
        .collect();
    let ones_vals = vec![1.0f32; d];
    let zeros_vals = vec![0.0f32; d];

    // Test both standard (256+4) and non-multiple-of-4 tail (255+2) so !j_ok barriers are covered.
    for &(m, n0, n1) in &[
        (8usize, 256usize, 4usize),
        (8usize, 255usize, 2usize),
        (5usize, 255usize, 2usize),
    ] {
        let wf0: Vec<f32> = (0..n0 * hc * d)
            .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.005)
            .collect();
        let wf1: Vec<f32> = (0..n1 * hc * d)
            .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.006)
            .collect();
        let w0_bytes = rlx_gguf::quantize(&wf0, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
        let w1_bytes = rlx_gguf::quantize(&wf1, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");

        let res_vals: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        let y_vals: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let inj_vals: Vec<f32> = (0..m * hc)
            .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 1.2)
            .collect();

        let mut g = Graph::new(&format!("wave12d_hc_mix_m{m}_n{n0}_{n1}"));
        let res = g.input("res", Shape::new(&[1, m, hc, d], DType::F32));
        let y = g.input("y", Shape::new(&[1, m, d], DType::F32));
        let inj_raw = g.input("inj_raw", Shape::new(&[m, hc], DType::F32));
        let gamma = g.param("gamma", Shape::new(&[hc * d], DType::F32));
        let ones = g.param("ones", Shape::new(&[d], DType::F32));
        let zeros = g.param("zeros", Shape::new(&[d], DType::F32));
        let w0 = g.param("w0", Shape::new(&[w0_bytes.len()], DType::U8));
        let w1 = g.param("w1", Shape::new(&[w1_bytes.len()], DType::U8));
        let inv_hc = g.add_node(
            Op::Constant {
                data: 0.25f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let two = g.add_node(
            Op::Constant {
                data: 2.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );

        let inj_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_raw, inv_hc],
            Shape::new(&[m, hc], DType::F32),
        );
        let inj_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![inj_s],
            Shape::new(&[m, hc], DType::F32),
        );
        let inj = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_sig, two],
            Shape::new(&[m, hc], DType::F32),
        );
        let w4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, 1],
            },
            vec![inj],
            Shape::new(&[1, m, hc, 1], DType::F32),
        );
        let y4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 1, d as i64],
            },
            vec![y],
            Shape::new(&[1, m, 1, d], DType::F32),
        );
        let placed = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![y4, w4],
            Shape::new(&[1, m, hc, d], DType::F32),
        );
        let comb = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![res, placed],
            Shape::new(&[1, m, hc, d], DType::F32),
        );
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, hc as i64, d as i64],
            },
            vec![comb],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat, ones, zeros],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let g2 = g.add_node(
            Op::Reshape {
                new_shape: vec![hc as i64, d as i64],
            },
            vec![gamma],
            Shape::new(&[hc, d], DType::F32),
        );
        let scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, g2],
            Shape::new(&[m, hc, d], DType::F32),
        );
        let norm_out = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![scaled],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let out0_raw = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0],
            Shape::new(&[m, n0], DType::F32),
        );
        let out0_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![out0_raw, inv_hc],
            Shape::new(&[m, n0], DType::F32),
        );
        let out0 = g.add_node(
            Op::Activation(Activation::Silu),
            vec![out0_s],
            Shape::new(&[m, n0], DType::F32),
        );
        let out1 = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w1],
            Shape::new(&[m, n1], DType::F32),
        );
        g.set_outputs(vec![comb, norm_out, out0, out1]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("gamma", &gamma_vals);
        c_cpu.set_param("ones", &ones_vals);
        c_cpu.set_param("zeros", &zeros_vals);
        c_cpu.set_param_typed("w0", &w0_bytes, DType::U8);
        c_cpu.set_param_typed("w1", &w1_bytes, DType::U8);
        let cpu = c_cpu.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);

        let mut direct: Option<Vec<Vec<f32>>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("gamma", &gamma_vals);
            c_met.set_param("ones", &ones_vals);
            c_met.set_param("zeros", &zeros_vals);
            c_met.set_param_typed("w0", &w0_bytes, DType::U8);
            c_met.set_param_typed("w1", &w1_bytes, DType::U8);
            let met = c_met.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);
            for i in 0..cpu.len() {
                let peak = cpu[i].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_abs = cpu[i]
                    .iter()
                    .zip(&met[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = if i >= 2
                    && rlx_ir::env::var("RLX_METAL_HC_MIX_MMA").as_deref() != Some("0")
                {
                    1e-2 * (1.0 + peak)
                } else {
                    2e-4 * (1.0 + peak)
                };
                assert!(
                    max_abs <= tol,
                    "wave12d_hc_mix m={m} n=({n0},{n1}) icb={icb_flag} out[{i}] max_abs={max_abs} > tol={tol}"
                );
                if let Some(ref dir) = direct {
                    let d_abs = dir[i]
                        .iter()
                        .zip(&met[i])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert_eq!(
                        d_abs, 0.0,
                        "wave12d_hc_mix icb vs direct out[{i}] d_abs={d_abs}"
                    );
                }
            }
            if direct.is_none() {
                direct = Some(met);
            }
        }
    }
}

#[test]
fn wave12d_icb_optimize_and_prefill_filter() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let dev = metal_device().expect("Metal device required");
    // 1) Real ICB build + optimizeIndirectCommandBuffer execution + parity.
    let n = 512usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 0.001).collect();
    let mut g = Graph::new("wave12d_icb_opt");
    let ga = g.input("a", Shape::new(&[1, n], DType::F32));
    let gb = g.input("b", Shape::new(&[1, n], DType::F32));
    let gs = g.add_node(
        Op::Activation(Activation::Silu),
        vec![ga],
        Shape::new(&[1, n], DType::F32),
    );
    let gm = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gs, gb],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![gm]);
    let cpu = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&[("a", &a), ("b", &b)])
        .remove(0);
    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let _opt = rlx_ir::env::scoped("RLX_METAL_ICB_OPTIMIZE", "1");
        let met = Session::new(Device::Metal)
            .compile(g)
            .run(&[("a", &a), ("b", &b)])
            .remove(0);
        let max_abs = cpu
            .iter()
            .zip(&met)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-5, "wave12d_icb_opt max_abs={max_abs}");
    }

    // 2) Prefill vs Verify vs Tiny schedule filtering in `should_compile_icb`.
    let make_mm = |m: u32| Thunk::DequantMatMulGguf {
        x: 0,
        w_q: 0,
        dst: 0,
        m,
        k: 2048,
        n: 2048,
        scheme: QuantScheme::GgufQ8_0,
        x_f16: false,
        dst_f16: false,
    };
    let make_grouped_64 = || Thunk::DequantGroupedMatMulGguf {
        input: 0,
        w_q: 0,
        expert_idx: 0,
        dst: 0,
        m: 64,
        k_dim: 512,
        n: 2048,
        num_experts: 256,
        scheme: QuantScheme::GgufQ4K,
        scale: None,
    };
    let dummy_copy = Thunk::Copy {
        src: 0,
        dst: 0,
        len: 1,
        dt: rlx_metal::thunk::HalfFlag::F32,
    };
    let mut prefill_thunks = vec![Thunk::Nop; 6680];
    for t in prefill_thunks.iter_mut().take(3000) {
        *t = dummy_copy.clone();
    }
    prefill_thunks[0] = make_mm(512);
    let mut verify_thunks = vec![dummy_copy.clone(); 3847];
    verify_thunks[0] = make_mm(8);
    verify_thunks[1] = make_grouped_64(); // Must NOT trigger prefill skip!
    let tiny_49 = vec![dummy_copy.clone(); 49];
    let drafter_236 = vec![dummy_copy; 236];

    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        assert!(
            !icb::should_compile_icb(&prefill_thunks),
            "prefill thunks.len()>=1000 & max_m>=128 must skip ICB"
        );
        assert!(
            icb::should_compile_icb(&verify_thunks),
            "verify m=8 (+grouped m=64) must keep ICB"
        );
        assert!(
            icb::should_compile_icb(&drafter_236),
            "drafter 236 must keep ICB"
        );
        {
            let _skip0 = rlx_ir::env::scoped("RLX_METAL_ICB_SKIP_PREFILL", "0");
            assert!(
                icb::should_compile_icb(&prefill_thunks),
                "RLX_METAL_ICB_SKIP_PREFILL=0 re-enables prefill ICB"
            );
        }
        {
            let _min = rlx_ir::env::scoped("RLX_METAL_ICB_MIN_CMDS", "64");
            assert!(
                !icb::should_compile_icb(&tiny_49),
                "min_cmds=64 must skip 49-thunk graph"
            );
            assert!(
                icb::should_compile_icb(&drafter_236),
                "min_cmds=64 must keep 236-thunk graph"
            );
        }
    }
    let _ = dev;
}

#[test]
fn wave12e_residency_set_lifecycle_and_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let md = metal_device().expect("Metal device required");
    let buf = md.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );
    let set = md
        .device
        .new_residency_set(2)
        .expect("macOS 15+ MTLResidencySet must be supported");
    unsafe {
        set.add_allocation_ptr(buf.as_ptr());
    }
    set.commit();
    set.request_residency();
    assert!(set.allocation_count() >= 1);
    assert!(set.allocated_size() >= buf.length());
    md.queue.add_residency_set(&set);
    md.queue.remove_residency_set(&set);
    set.end_residency();

    let n = 1024usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 0.001).collect();
    let mut g = Graph::new("wave12e_residency_parity");
    let ga = g.input("a", Shape::new(&[1, n], DType::F32));
    let gb = g.input("b", Shape::new(&[1, n], DType::F32));
    let gs = g.add_node(
        Op::Activation(Activation::Silu),
        vec![ga],
        Shape::new(&[1, n], DType::F32),
    );
    let gm = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gs, gb],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![gm]);
    let cpu = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&[("a", &a), ("b", &b)])
        .remove(0);

    let _res = rlx_ir::env::scoped("RLX_METAL_RESIDENCY_SET", "1");
    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let met = Session::new(Device::Metal)
        .compile(g)
        .run(&[("a", &a), ("b", &b)])
        .remove(0);
    let max_abs = cpu
        .iter()
        .zip(&met)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= 1e-5,
        "wave12e_residency_parity max_abs={max_abs}"
    );
}

#[test]
fn wave16_hc_collapse_prefill_q8_and_q6k_direct_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (k, d, hc) = (256usize, 2048usize, 4usize);
    for m in [64usize, 100usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.6)
            .collect();
        let xn: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.007).cos() * 0.5)
            .collect();

        for (label, scheme) in [
            ("q8_0", QuantScheme::GgufQ8_0),
            ("q6_k", QuantScheme::GgufQ6K),
        ] {
            let w_bytes: Vec<u8> = match scheme {
                QuantScheme::GgufQ8_0 => {
                    let wf: Vec<f32> = (0..hc * d * k)
                        .map(|i| ((i as f32) * 0.017).sin() * 0.3)
                        .collect();
                    rlx_gguf::quantize(&wf, rlx_gguf::GgmlType::Q8_0).expect("quantize q8 hc")
                }
                QuantScheme::GgufQ6K => {
                    let mut out = Vec::with_capacity(hc * d * 210);
                    for b in 0..(hc * d) {
                        let mut blk = vec![0u8; 210];
                        for (i, byte) in blk[..208].iter_mut().enumerate() {
                            *byte = ((i as u32)
                                .wrapping_mul(37)
                                .wrapping_add((b as u32).wrapping_mul(101))
                                & 0xff) as u8;
                        }
                        blk[208..210].copy_from_slice(
                            &half::f16::from_f32(0.002 * ((b % 7) as f32 + 1.0)).to_le_bytes(),
                        );
                        out.extend_from_slice(&blk);
                    }
                    out
                }
                _ => unreachable!(),
            };

            let mut g = Graph::new(&format!("wave16_hc_collapse_prefill_m{m}_{label}"));
            let x_n = g.input("lo", Shape::new(&[m, k], DType::F32));
            let w_q = g.param("w_up", Shape::new(&[w_bytes.len()], DType::U8));
            let xn_n = g.input("xn", Shape::new(&[1, m, hc, d], DType::F32));
            let gate = g.add_node(
                Op::DequantMatMul { scheme },
                vec![x_n, w_q],
                Shape::new(&[m, hc * d], DType::F32),
            );
            let sig = g.add_node(
                Op::Activation(Activation::Sigmoid),
                vec![gate],
                Shape::new(&[m, hc * d], DType::F32),
            );
            let xn_flat = g.add_node(
                Op::Reshape {
                    new_shape: vec![m as i64, (hc * d) as i64],
                },
                vec![xn_n],
                Shape::new(&[m, hc * d], DType::F32),
            );
            let gated = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![xn_flat, sig],
                Shape::new(&[m, hc * d], DType::F32),
            );
            let gated4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, m as i64, hc as i64, d as i64],
                },
                vec![gated],
                Shape::new(&[1, m, hc, d], DType::F32),
            );
            let mean = g.add_node(
                Op::Reduce {
                    op: ReduceOp::Mean,
                    axes: vec![2],
                    keep_dim: false,
                },
                vec![gated4],
                Shape::new(&[1, m, d], DType::F32),
            );
            g.set_outputs(vec![mean]);

            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param_typed("w_up", &w_bytes, DType::U8);
            let cpu = c_cpu.run(&[("lo", &x), ("xn", &xn)]).remove(0);
            let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 5e-3 * (1.0 + peak);

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut c_metal = Session::new(Device::Metal).compile(g.clone());
                c_metal.set_param_typed("w_up", &w_bytes, DType::U8);
                let metal = c_metal.run(&[("lo", &x), ("xn", &xn)]).remove(0);
                let max_abs = cpu
                    .iter()
                    .zip(&metal)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "wave16_hc_collapse_prefill_m{m}_{label} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "wave16_hc_collapse_prefill_m{m}_{label} icb={icb_flag}: max_abs={max_abs} > tol={tol}"
                );
            }
        }
    }
}

#[test]
fn wave17a_llada2_gate_moe_spec_budget_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    register_gate_for_test();
    let (rows, num_experts, top_k) = (8usize, 256usize, 8usize);
    let logits: Vec<f32> = (0..rows * num_experts)
        .map(|i| (((i * 41 + 13) % 211) as f32 - 105.0) * 0.06)
        .collect();

    let mut g = Graph::new("wave17a_llada2_moe_spec_budget");
    let lin = g.input("logits", Shape::new(&[rows, num_experts], DType::F32));
    let soft = g.add_node(
        Op::Softmax { axis: -1 },
        vec![lin],
        Shape::new(&[rows, num_experts], DType::F32),
    );
    let attrs = gate_attrs(1, 1, top_k as u32, 1.0, num_experts as u32);
    let gate = g.add_node(
        Op::Custom {
            name: GATE_OP_NAME.to_string(),
            num_inputs: 2,
            attrs,
        },
        vec![soft, soft],
        Shape::new(&[rows, top_k * 2], DType::F32),
    );
    g.set_outputs(vec![gate]);

    let _fuse = rlx_ir::env::scoped("RLX_METAL_FUSE_GATE_SOFTMAX", "1");
    let exact_met = {
        let _budget = rlx_ir::env::scoped("RLX_MOE_SPEC_BUDGET", "0");
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let mut c = Session::new(Device::Metal).compile(g.clone());
        c.run(&[("logits", &logits)]).remove(0)
    };

    for icb_flag in ["0", "1"] {
        let _budget = rlx_ir::env::scoped("RLX_MOE_SPEC_BUDGET", "16");
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c = Session::new(Device::Metal).compile(g.clone());
        let budgeted = c.run(&[("logits", &logits)]).remove(0);

        // Row 0 (position 0 / bonus token) must match unconstrained exact routing identically.
        let r0_max_abs = exact_met[..top_k * 2]
            .iter()
            .zip(&budgeted[..top_k * 2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            r0_max_abs < 1e-5,
            "wave17a_moe_spec icb={icb_flag}: row 0 drifted max_abs={r0_max_abs}"
        );

        let mut unique = std::collections::HashSet::new();
        for r in 0..rows {
            let off = r * top_k * 2;
            let mut sum_w = 0.0f32;
            for k in 0..top_k {
                let id = budgeted[off + k] as usize;
                assert!(id < num_experts, "invalid expert id {id}");
                unique.insert(id);
                let w = budgeted[off + top_k + k];
                assert!(w >= 0.0, "negative weight {w}");
                sum_w += w;
            }
            assert!(
                (sum_w - 1.0).abs() < 1e-4,
                "wave17a_moe_spec icb={icb_flag} row={r}: sum_w={sum_w} != 1.0"
            );
        }
        assert!(
            unique.len() <= 16,
            "wave17a_moe_spec icb={icb_flag}: unique_experts={} > 16",
            unique.len()
        );
    }
}

#[test]
fn wave20_bf16_mma_m8_and_m16_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _shadow = rlx_ir::env::scoped("RLX_ENABLE_BF16_SHADOW", "1");
    let _f16w = rlx_ir::env::scoped("RLX_METAL_F16W_MMA", "1");
    for &(m, k, n) in &[(8usize, 2048usize, 256usize), (16usize, 256usize, 256usize)] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let w_bf16_exact: Vec<f32> = (0..k * n)
            .map(|i| {
                let raw = (((i * 29 + 3) % 131) as f32 - 65.0) * 0.02;
                f32::from_bits(raw.to_bits() & 0xFFFF_0000)
            })
            .collect();

        let mut g = Graph::new(&format!("wave20_bf16_mma_{m}_{k}_{n}"));
        let xin = g.input("x", Shape::new(&[m, k], DType::F32));
        let wp = g.param("w", Shape::new(&[k, n], DType::F32));
        let y1 = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
        let w2 = g.param("w2", Shape::new(&[n, n], DType::F32));
        let y2 = g.add_node(Op::MatMul, vec![y1, w2], Shape::new(&[m, n], DType::F32));
        g.set_outputs(vec![y1, y2]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("w", &w_bf16_exact);
        c_cpu.set_param("w2", &w_bf16_exact[..n * n]);
        let cpu_out = c_cpu.run(&[("x", &x)]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("w", &w_bf16_exact);
            c_met.set_param("w2", &w_bf16_exact[..n * n]);
            let met_out = c_met.run(&[("x", &x)]);
            let max_abs = cpu_out[0]
                .iter()
                .zip(&met_out[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 5e-2,
                "wave20 bf16 mma m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > 5e-2"
            );
        }
    }
}

#[test]
fn wave20_2_f16w_mma_sk_odd_n257_and_m9_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _f16w = rlx_ir::env::scoped("RLX_METAL_F16W_MMA", "1");
    let _f16w_sk = rlx_ir::env::scoped("RLX_METAL_F16W_MMA_SK", "1");
    for &(m, k, n) in &[
        (8usize, 2048usize, 257usize),
        (9usize, 2048usize, 256usize),
        (9usize, 10240usize, 2048usize),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        // Exact F16-representable F32 values (lower 16 bits zero AND finite <= 65504)
        // so `ensure_bf16_shadow_weights` mirrors `f32_to_f16` exactly.
        let w_f16_exact: Vec<f32> = (0..k * n)
            .map(|i| {
                let raw = (((i * 23 + 11) % 113) as f32 - 56.0) * 0.015;
                let h = half::f16::from_f32(raw);
                let h_f32 = h.to_f32();
                f32::from_bits(h_f32.to_bits() & 0xFFFF_0000)
            })
            .collect();
        let mut g = Graph::new(&format!("wave20_2_f16w_{m}_{k}_{n}"));
        let xin = g.input("x", Shape::new(&[m, k], DType::F32));
        let wp = g.param("w", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("w", &w_f16_exact);
        let cpu_out = c_cpu.run(&[("x", &x)]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("w", &w_f16_exact);
            let met_out = c_met.run(&[("x", &x)]);
            let max_abs = cpu_out[0]
                .iter()
                .zip(&met_out[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 5e-2,
                "wave20_2 f16w sk m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > 5e-2"
            );
        }
    }
}

#[test]
fn wave21a_f32w_mma_sk_odd_n257_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _f16_mma = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
    let _f32w_sk = rlx_ir::env::scoped("RLX_METAL_F32W_MMA_SK", "1");
    for &(m, k, n) in &[
        (8usize, 2048usize, 257usize),
        (9usize, 2048usize, 257usize),
        (8usize, 2048usize, 256usize),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        // Deliberately non-F16-exact F32 weights (non-zero lower mantissa bits)
        // so `ensure_bf16_shadow_weights` skips F16 shadowing (`f16w=false`)
        // and exercises `sgemm_f32w_mma_{m8|m16}_sk_off`.
        let w_f32: Vec<f32> = (0..k * n)
            .map(|i| ((((i * 29 + 7) % 131) as f32 - 65.0) * 0.0137) + 1.23e-4)
            .collect();
        let mut g = Graph::new(&format!("wave21a_f32w_{m}_{k}_{n}"));
        let xin = g.input("x", Shape::new(&[m, k], DType::F32));
        let wp = g.param("w", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("w", &w_f32);
        let cpu_out = c_cpu.run(&[("x", &x)]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param("w", &w_f32);
            let met_out = c_met.run(&[("x", &x)]);
            let max_abs = cpu_out[0]
                .iter()
                .zip(&met_out[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 5e-2,
                "wave21a f32w sk m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs} > 5e-2"
            );
        }
    }
}

#[test]
fn wave23_m16_verify_kernels_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _f16_mma = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
    let _q8_sk = rlx_ir::env::scoped("RLX_Q8_SK", "1");
    let _q8_small = rlx_ir::env::scoped("RLX_METAL_Q8_SMALL_N_SK", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "1");
    let f = DType::F32;

    // 1) MoE IQ4_XS gate+up+SwiGLU + Q4_K down at m=128 (b=16 * topk=8)
    {
        let (m, k, inter, out_n, e) = (128usize, 2048usize, 512usize, 2048usize, 64usize);
        let synth_iq4xs = |rows_per_e: usize, cols: usize, seed: u32| -> Vec<u8> {
            let nb = cols / 256;
            let row_bytes = nb * 136;
            let mut out = vec![0u8; e * rows_per_e * row_bytes];
            for (i, b) in out.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(seed).wrapping_add(19) & 0xff) as u8;
            }
            for blk_idx in 0..(e * rows_per_e * nb) {
                let off = blk_idx * 136;
                let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
                out[off] = d[0];
                out[off + 1] = d[1];
            }
            out
        };
        let synth_q4k = |rows_per_e: usize, cols: usize| -> Vec<u8> {
            let nb = cols / 256;
            let row_bytes = nb * 144;
            let mut out = vec![0u8; e * rows_per_e * row_bytes];
            for (i, b) in out.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(59).wrapping_add(31) & 0xff) as u8;
            }
            for blk_idx in 0..(e * rows_per_e * nb) {
                let off = blk_idx * 144;
                let d = half::f16::from_f32(0.003).to_le_bytes();
                let dmin = half::f16::from_f32(0.001).to_le_bytes();
                out[off] = d[0];
                out[off + 1] = d[1];
                out[off + 2] = dmin[0];
                out[off + 3] = dmin[1];
            }
            out
        };
        let wg = synth_iq4xs(inter, k, 37);
        let wu = synth_iq4xs(inter, k, 71);
        let wd = synth_q4k(out_n, inter);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let e_idx: Vec<f32> = (0..m)
            .map(|r| {
                if r < 16 {
                    3.0
                } else if r < 30 {
                    17.0
                } else {
                    ((r * 7) % e) as f32
                }
            })
            .collect();
        let mut g = Graph::new("wave23_moe_m128");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m, inter], f),
        );
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![act, wd_p, e_in],
            Shape::new(&[m, out_n], f),
        );
        g.set_outputs(vec![act, down]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wu", &wu, DType::U8);
        c_cpu.set_param_typed("wd", &wd, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);
        let mut direct: Option<Vec<Vec<f32>>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            c_met.set_param_typed("wd", &wd, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);
            for idx in 0..2 {
                let peak = cpu[idx].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 1e-3 * (1.0 + peak);
                let max_abs = cpu[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= tol,
                    "wave23 moe out[{idx}] icb={icb_flag}: {max_abs} > {tol}"
                );
            }
            if let Some(ref d0) = direct {
                for idx in 0..2 {
                    let d_abs = d0[idx]
                        .iter()
                        .zip(&met[idx])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert_eq!(d_abs, 0.0, "wave23 moe out[{idx}] icb vs direct {d_abs}");
                }
            } else {
                direct = Some(met);
            }
        }
    }

    // 2) Dense Q5_K, Q6_K, and Q8_0 (non-split-K + split-K small-n) at m=16
    for &(label, scheme, m, k, n) in &[
        ("q5k_m16", QuantScheme::GgufQ5K, 16usize, 2048usize, 512usize),
        ("q6k_m16", QuantScheme::GgufQ6K, 16usize, 2048usize, 512usize),
        ("q8_m16", QuantScheme::GgufQ8_0, 16usize, 2048usize, 512usize),
        (
            "q8_m16_sk32",
            QuantScheme::GgufQ8_0,
            16usize,
            2048usize,
            32usize,
        ),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 131) as f32 - 65.0) * 0.01)
            .collect();
        let w_bytes: Vec<u8> = match scheme {
            QuantScheme::GgufQ5K => {
                let wf: Vec<f32> = (0..n * k)
                    .map(|i| (((i * 23 + 11) % 97) as f32 - 48.0) * 0.008)
                    .collect();
                rlx_gguf::quantize(&wf, rlx_gguf::GgmlType::Q5K).expect("q5k")
            }
            QuantScheme::GgufQ8_0 => {
                let wf: Vec<f32> = (0..n * k)
                    .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.007)
                    .collect();
                rlx_gguf::quantize(&wf, rlx_gguf::GgmlType::Q8_0).expect("q8")
            }
            QuantScheme::GgufQ6K => {
                let nb = k / 256;
                let mut out = Vec::with_capacity(n * nb * 210);
                for row in 0..n {
                    for b in 0..nb {
                        let mut blk = vec![0u8; 210];
                        for (i, byte) in blk[..208].iter_mut().enumerate() {
                            *byte = (((i as u32)
                                .wrapping_mul(37)
                                .wrapping_add(((row * nb + b) as u32).wrapping_mul(101)))
                                & 0xff) as u8;
                        }
                        blk[208..210].copy_from_slice(
                            &half::f16::from_f32(0.002 * (((row + b) % 7) as f32 + 1.0))
                                .to_le_bytes(),
                        );
                        out.extend_from_slice(&blk);
                    }
                }
                out
            }
            _ => unreachable!(),
        };
        let mut g = Graph::new(&format!("wave23_dense_{label}"));
        let xin = g.input("x", Shape::new(&[m, k], f));
        let wp = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul { scheme },
            vec![xin, wp],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y]);
        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);
        let mut direct: Option<Vec<f32>> = None;
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &w_bytes, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "wave23 {label} icb={icb_flag}: {max_abs} > {tol}"
            );
            if let Some(ref d0) = direct {
                let d_abs = d0
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    d_abs <= 1e-6,
                    "wave23 {label} icb vs direct d_abs={d_abs}"
                );
            } else {
                direct = Some(met);
            }
        }
    }

    // 3) Qwen4 HC collapse m=16 + HC combine+rmsnorm+mix m=16
    {
        let (m, k, d, hc, n0, n1) = (16usize, 256usize, 2048usize, 4usize, 256usize, 4usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.6)
            .collect();
        let xn: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.007).cos() * 0.5)
            .collect();
        let wf_up: Vec<f32> = (0..hc * d * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let w_up = rlx_gguf::quantize(&wf_up, rlx_gguf::GgmlType::Q8_0).expect("q8 hc");
        let mut g = Graph::new("wave23_hc_collapse_m16");
        let x_n = g.input("lo", Shape::new(&[m, k], f));
        let w_q = g.param("w_up", Shape::new(&[w_up.len()], DType::U8));
        let xn_n = g.input("xn", Shape::new(&[1, m, hc, d], f));
        let gate = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x_n, w_q],
            Shape::new(&[m, hc * d], f),
        );
        let sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![gate],
            Shape::new(&[m, hc * d], f),
        );
        let xn_flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![xn_n],
            Shape::new(&[m, hc * d], f),
        );
        let gated = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![xn_flat, sig],
            Shape::new(&[m, hc * d], f),
        );
        let gated4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, d as i64],
            },
            vec![gated],
            Shape::new(&[1, m, hc, d], f),
        );
        let mean = g.add_node(
            Op::Reduce {
                op: ReduceOp::Mean,
                axes: vec![2],
                keep_dim: false,
            },
            vec![gated4],
            Shape::new(&[1, m, d], f),
        );
        g.set_outputs(vec![mean]);
        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w_up", &w_up, DType::U8);
        let cpu = c_cpu.run(&[("lo", &x), ("xn", &xn)]).remove(0);
        let tol = 5e-3 * (1.0 + cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w_up", &w_up, DType::U8);
            let met = c_met.run(&[("lo", &x), ("xn", &xn)]).remove(0);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "wave23 hc_collapse_m16 icb={icb_flag}: {max_abs} > {tol}"
            );
        }

        let wf0: Vec<f32> = (0..n0 * hc * d)
            .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.005)
            .collect();
        let wf1: Vec<f32> = (0..n1 * hc * d)
            .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.006)
            .collect();
        let w0_bytes = rlx_gguf::quantize(&wf0, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
        let w1_bytes = rlx_gguf::quantize(&wf1, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");
        let gamma_vals: Vec<f32> = (0..hc * d)
            .map(|i| 0.8 + 0.4 * ((i as f32) * 0.003).sin())
            .collect();
        let ones_vals = vec![1.0f32; d];
        let zeros_vals = vec![0.0f32; d];
        let res_vals: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        let y_vals: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let inj_vals: Vec<f32> = (0..m * hc)
            .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 1.2)
            .collect();

        let mut g2 = Graph::new("wave23_hc_combine_m16");
        let res = g2.input("res", Shape::new(&[1, m, hc, d], f));
        let y = g2.input("y", Shape::new(&[1, m, d], f));
        let inj_raw = g2.input("inj_raw", Shape::new(&[m, hc], f));
        let gamma = g2.param("gamma", Shape::new(&[hc * d], f));
        let ones = g2.param("ones", Shape::new(&[d], f));
        let zeros = g2.param("zeros", Shape::new(&[d], f));
        let w0 = g2.param("w0", Shape::new(&[w0_bytes.len()], DType::U8));
        let w1 = g2.param("w1", Shape::new(&[w1_bytes.len()], DType::U8));
        let inv_hc = g2.add_node(
            Op::Constant {
                data: 0.25f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], f),
        );
        let two = g2.add_node(
            Op::Constant {
                data: 2.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], f),
        );
        let inj_s = g2.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_raw, inv_hc],
            Shape::new(&[m, hc], f),
        );
        let inj_sig = g2.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![inj_s],
            Shape::new(&[m, hc], f),
        );
        let inj = g2.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_sig, two],
            Shape::new(&[m, hc], f),
        );
        let w4 = g2.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, 1],
            },
            vec![inj],
            Shape::new(&[1, m, hc, 1], f),
        );
        let y4 = g2.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 1, d as i64],
            },
            vec![y],
            Shape::new(&[1, m, 1, d], f),
        );
        let placed = g2.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![y4, w4],
            Shape::new(&[1, m, hc, d], f),
        );
        let comb = g2.add_node(
            Op::Binary(BinaryOp::Add),
            vec![res, placed],
            Shape::new(&[1, m, hc, d], f),
        );
        let flat = g2.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, hc as i64, d as i64],
            },
            vec![comb],
            Shape::new(&[m, hc, d], f),
        );
        let normed = g2.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat, ones, zeros],
            Shape::new(&[m, hc, d], f),
        );
        let gg = g2.add_node(
            Op::Reshape {
                new_shape: vec![hc as i64, d as i64],
            },
            vec![gamma],
            Shape::new(&[hc, d], f),
        );
        let scaled = g2.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, gg],
            Shape::new(&[m, hc, d], f),
        );
        let norm_out = g2.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![scaled],
            Shape::new(&[m, hc * d], f),
        );
        let out0_raw = g2.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0],
            Shape::new(&[m, n0], f),
        );
        let out0_s = g2.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![out0_raw, inv_hc],
            Shape::new(&[m, n0], f),
        );
        let out0 = g2.add_node(
            Op::Activation(Activation::Silu),
            vec![out0_s],
            Shape::new(&[m, n0], f),
        );
        let out1 = g2.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w1],
            Shape::new(&[m, n1], f),
        );
        g2.set_outputs(vec![comb, norm_out, out0, out1]);
        let mut c2_cpu = Session::new(Device::Cpu).compile(g2.clone());
        c2_cpu.set_param("gamma", &gamma_vals);
        c2_cpu.set_param("ones", &ones_vals);
        c2_cpu.set_param("zeros", &zeros_vals);
        c2_cpu.set_param_typed("w0", &w0_bytes, DType::U8);
        c2_cpu.set_param_typed("w1", &w1_bytes, DType::U8);
        let cpu2 = c2_cpu.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c2_met = Session::new(Device::Metal).compile(g2.clone());
            c2_met.set_param("gamma", &gamma_vals);
            c2_met.set_param("ones", &ones_vals);
            c2_met.set_param("zeros", &zeros_vals);
            c2_met.set_param_typed("w0", &w0_bytes, DType::U8);
            c2_met.set_param_typed("w1", &w1_bytes, DType::U8);
            let met2 = c2_met.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);
            for i in 0..cpu2.len() {
                let peak = cpu2[i].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol2 = 5e-3 * (1.0 + peak);
                let max_abs = cpu2[i]
                    .iter()
                    .zip(&met2[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= tol2,
                    "wave23 hc_combine_m16 out[{i}] icb={icb_flag}: {max_abs} > {tol2}"
                );
            }
        }
    }

    // 4) SDPA verify d=256 seq_q=16 (causal + bias)
    {
        let (b, sq, sk, heads, kv_heads, hd) = (1usize, 16usize, 512usize, 16usize, 2usize, 256usize);
        let q: Vec<f32> = (0..b * sq * heads * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let k: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.023).cos() * 0.35)
            .collect();
        let v: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.029).sin() * 0.45)
            .collect();
        for (label, mask_kind) in [("causal_m16", MaskKind::Causal), ("bias_m16", MaskKind::Bias)] {
            let mut g = Graph::new(&format!("wave23_sdpa_{label}"));
            let qn = g.input("q", Shape::new(&[b, sq, heads * hd], f));
            let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], f));
            let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], f));
            let (inputs, mask_data) = if mask_kind == MaskKind::Bias {
                let mut m = vec![-1e9f32; b * heads * sq * sk];
                for hi in 0..heads {
                    for qi in 0..sq {
                        for ki in 64..=(sk - sq + qi) {
                            m[(hi * sq + qi) * sk + ki] = 0.0;
                        }
                    }
                }
                let mn = g.input("m", Shape::new(&[b, heads, sq, sk], f));
                (vec![qn, kn, vn, mn], m)
            } else {
                (vec![qn, kn, vn], Vec::new())
            };
            let out = g.add_node(
                Op::Attention {
                    num_heads: heads,
                    head_dim: hd,
                    v_head_dim: None,
                    mask_kind,
                    score_scale: None,
                    attn_logit_softcap: None,
                },
                inputs,
                Shape::new(&[b, sq, heads * hd], f),
            );
            g.set_outputs(vec![out]);
            let feed: Vec<(&str, &[f32])> = if mask_kind == MaskKind::Bias {
                vec![("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)]
            } else {
                vec![("q", &q), ("k", &k), ("v", &v)]
            };
            let cpu = Session::new(Device::Cpu).compile(g.clone()).run(&feed);
            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let met = Session::new(Device::Metal).compile(g.clone()).run(&feed);
                let max_abs = cpu[0]
                    .iter()
                    .zip(&met[0])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 5e-3,
                    "wave23 sdpa {label} icb={icb_flag}: {max_abs} > 5e-3"
                );
            }
        }
    }
}

#[test]
fn wave25_mma_and_gdn_t4_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _steel = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let f = DType::F32;

    // 1) qwen4_gdn_lazy_fused3 with tiles=4 + float4 carry/checkpoint I/O (seq=8 & 16, ckpt true/false)
    {
        let _t4 = rlx_ir::env::scoped("RLX_METAL_GDN_FUSED3_TILES", "4");
        let (nk, nv, n) = (2usize, 4usize, 128usize);
        let key_dim = nk * n;
        let val_dim = nv * n;
        let conv_dim = 2 * key_dim + val_dim;

        for seq in [8usize, 16usize] {
            for (save_ckpt, with_pad) in [(true, true), (false, false)] {
                let mut g = Graph::new(&format!("wave25_gdn_t4_s{seq}_ckpt{save_ckpt}"));
                let x = g.input("x", Shape::new(&[1, seq, conv_dim], f));
                let conv_in = g.input("conv_in", Shape::new(&[1, 3, conv_dim], f));
                let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
                let alpha = g.input("alpha", Shape::new(&[seq, nv], f));
                let beta_pre = g.input("beta", Shape::new(&[seq, nv], f));
                let z_in = g.input("z", Shape::new(&[seq, val_dim], f));
                let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
                let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
                let scan_st = g.input("scan_state", Shape::new(&[1, nv, n, n], f));
                let norm_g = g.param("ssm_norm", Shape::new(&[n], f));
                let norm_zb = g.param("ssm_norm.zb", Shape::new(&[n], f));
                let ones = g.param("l2_ones", Shape::new(&[n], f));
                let zeros = g.param("l2_zeros", Shape::new(&[n], f));
                let inv_sqrt_n = g.param("gdn.q_l2.inv_sqrt_n", Shape::new(&[1], f));
                let pad_in = if with_pad {
                    Some(g.input("pad_keep", Shape::new(&[seq], f)))
                } else {
                    None
                };

                let w2 = g.add_node(
                    Op::Reshape {
                        new_shape: vec![conv_dim as i64, 4],
                    },
                    vec![conv_w],
                    Shape::new(&[conv_dim, 4], f),
                );
                let padded = g.add_node(
                    Op::Concat { axis: 1 },
                    vec![conv_in, x],
                    Shape::new(&[1, 3 + seq, conv_dim], f),
                );
                let mut acc: Option<NodeId> = None;
                for j in 0..4usize {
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
                        Some(a) => g.add_node(
                            Op::Binary(BinaryOp::Add),
                            vec![a, term],
                            Shape::new(&[1, seq, conv_dim], f),
                        ),
                        None => term,
                    });
                }
                let silu = g.add_node(
                    Op::Activation(Activation::Silu),
                    vec![acc.unwrap()],
                    Shape::new(&[1, seq, conv_dim], f),
                );
                let q_p = g.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: 0,
                        len: key_dim,
                    },
                    vec![silu],
                    Shape::new(&[1, seq, key_dim], f),
                );
                let k_p = g.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: key_dim,
                        len: key_dim,
                    },
                    vec![silu],
                    Shape::new(&[1, seq, key_dim], f),
                );
                let v_p = g.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: 2 * key_dim,
                        len: val_dim,
                    },
                    vec![silu],
                    Shape::new(&[1, seq, val_dim], f),
                );
                let l2 = |g: &mut Graph, inp: NodeId| {
                    let r = g.add_node(
                        Op::Reshape {
                            new_shape: vec![1, seq as i64, nk as i64, n as i64],
                        },
                        vec![inp],
                        Shape::new(&[1, seq, nk, n], f),
                    );
                    let rn = g.add_node(
                        Op::RmsNorm {
                            axis: -1,
                            eps: 1e-6 / n as f32,
                        },
                        vec![r, ones, zeros],
                        Shape::new(&[1, seq, nk, n], f),
                    );
                    g.add_node(
                        Op::Binary(BinaryOp::Mul),
                        vec![rn, inv_sqrt_n],
                        Shape::new(&[1, seq, nk, n], f),
                    )
                };
                let q_l2 = l2(&mut g, q_p);
                let k_l2 = l2(&mut g, k_p);
                let q_rep = g.add_node(
                    Op::Concat { axis: 2 },
                    vec![q_l2; nv / nk],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let k_rep = g.add_node(
                    Op::Concat { axis: 2 },
                    vec![k_l2; nv / nk],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let v4 = g.add_node(
                    Op::Reshape {
                        new_shape: vec![1, seq as i64, nv as i64, n as i64],
                    },
                    vec![v_p],
                    Shape::new(&[1, seq, nv, n], f),
                );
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
                let g_raw = g.add_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![ssm_a, sp],
                    Shape::new(&[seq, nv], f),
                );
                let b_raw = g.add_node(
                    Op::Activation(Activation::Sigmoid),
                    vec![beta_pre],
                    Shape::new(&[seq, nv], f),
                );
                let (g_masked, b_masked) = if let Some(pk) = pad_in {
                    let pk_r = g.add_node(
                        Op::Reshape {
                            new_shape: vec![seq as i64, 1],
                        },
                        vec![pk],
                        Shape::new(&[seq, 1], f),
                    );
                    (
                        g.add_node(
                            Op::Binary(BinaryOp::Mul),
                            vec![g_raw, pk_r],
                            Shape::new(&[seq, nv], f),
                        ),
                        g.add_node(
                            Op::Binary(BinaryOp::Mul),
                            vec![b_raw, pk_r],
                            Shape::new(&[seq, nv], f),
                        ),
                    )
                } else {
                    (g_raw, b_raw)
                };
                let gate_g = g.add_node(
                    Op::Reshape {
                        new_shape: vec![1, seq as i64, nv as i64],
                    },
                    vec![g_masked],
                    Shape::new(&[1, seq, nv], f),
                );
                let beta = g.add_node(
                    Op::Reshape {
                        new_shape: vec![1, seq as i64, nv as i64],
                    },
                    vec![b_masked],
                    Shape::new(&[1, seq, nv], f),
                );
                let out_elems = seq * nv * n;
                let ckpt_elems = out_elems * n;
                let gdn_shape = if save_ckpt {
                    Shape::new(&[out_elems + ckpt_elems], f)
                } else {
                    Shape::new(&[1, seq, nv, n], f)
                };
                let packed = g.add_node(
                    Op::GatedDeltaNet {
                        state_size: n,
                        carry_state: true,
                        gate_per_channel: false,
                    },
                    vec![q_rep, k_rep, v4, gate_g, beta, scan_st],
                    gdn_shape,
                );
                let y4 = if save_ckpt {
                    let y_flat = g.add_node(
                        Op::Narrow {
                            axis: 0,
                            start: 0,
                            len: out_elems,
                        },
                        vec![packed],
                        Shape::new(&[out_elems], f),
                    );
                    g.add_node(
                        Op::Reshape {
                            new_shape: vec![1, seq as i64, nv as i64, n as i64],
                        },
                        vec![y_flat],
                        Shape::new(&[1, seq, nv, n], f),
                    )
                } else {
                    packed
                };
                let normed = g.add_node(
                    Op::RmsNorm {
                        axis: -1,
                        eps: 1e-6,
                    },
                    vec![y4, norm_g, norm_zb],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let z4 = g.add_node(
                    Op::Reshape {
                        new_shape: vec![1, seq as i64, nv as i64, n as i64],
                    },
                    vec![z_in],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let z_act = g.add_node(
                    Op::Activation(Activation::Silu),
                    vec![z4],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let gated = g.add_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![normed, z_act],
                    Shape::new(&[1, seq, nv, n], f),
                );
                let flat = g.add_node(
                    Op::Reshape {
                        new_shape: vec![seq as i64, val_dim as i64],
                    },
                    vec![gated],
                    Shape::new(&[seq, val_dim], f),
                );
                g.set_outputs(vec![flat, packed]);

                let matches = rlx_metal::qwen4_prep::pure_ir_match(&g);
                assert_eq!(matches.gdn_lazy_fused3.len(), 1);
                assert_eq!(matches.gdn_lazy_fused3[0].spec.save_checkpoints, save_ckpt);

                let x_v: Vec<f32> = (0..seq * conv_dim)
                    .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.03)
                    .collect();
                let cin_v: Vec<f32> = (0..3 * conv_dim)
                    .map(|i| (((i * 11 + 1) % 37) as f32 - 18.0) * 0.03)
                    .collect();
                let cw_v: Vec<f32> = (0..conv_dim * 4)
                    .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.04)
                    .collect();
                let a_v: Vec<f32> = (0..seq * nv)
                    .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
                    .collect();
                let b_v: Vec<f32> = (0..seq * nv)
                    .map(|i| (((i * 17 + 9) % 23) as f32 - 11.0) * 0.06)
                    .collect();
                let z_v: Vec<f32> = (0..seq * val_dim)
                    .map(|i| (((i * 19 + 4) % 43) as f32 - 21.0) * 0.04)
                    .collect();
                let ssm_a_v: Vec<f32> = (0..nv).map(|i| -0.08 * (i as f32 + 1.0)).collect();
                let dt_b_v: Vec<f32> = (0..nv).map(|i| 0.1 * (i as f32 - 1.5)).collect();
                let st_v: Vec<f32> = (0..nv * n * n)
                    .map(|i| (((i * 3 + 1) % 53) as f32 - 26.0) * 0.004)
                    .collect();
                let ng_v: Vec<f32> = (0..n).map(|i| 0.8 + (i as f32) * 0.002).collect();
                let zb_v = vec![0.0f32; n];
                let ones_v = vec![1.0f32; n];
                let inv_v = vec![1.0f32 / (n as f32).sqrt()];
                let pad_v: Vec<f32> = (0..seq).map(|t| if t < seq - 3 { 1.0 } else { 0.0 }).collect();

                macro_rules! bind_p {
                    ($c:expr) => {
                        $c.set_param("conv_w", &cw_v);
                        $c.set_param("ssm_a", &ssm_a_v);
                        $c.set_param("dt_bias", &dt_b_v);
                        $c.set_param("ssm_norm", &ng_v);
                        $c.set_param("ssm_norm.zb", &zb_v);
                        $c.set_param("l2_ones", &ones_v);
                        $c.set_param("l2_zeros", &zb_v);
                        $c.set_param("gdn.q_l2.inv_sqrt_n", &inv_v);
                    };
                }
                let mut feeds: Vec<(&str, &[f32])> = vec![
                    ("x", &x_v),
                    ("conv_in", &cin_v),
                    ("alpha", &a_v),
                    ("beta", &b_v),
                    ("z", &z_v),
                    ("scan_state", &st_v),
                ];
                if with_pad {
                    feeds.push(("pad_keep", &pad_v));
                }
                let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
                bind_p!(c_cpu);
                let cpu = c_cpu.run(&feeds);

                for icb_flag in ["0", "1"] {
                    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                    let mut c_met = Session::new(Device::Metal).compile(g.clone());
                    bind_p!(c_met);
                    let met = c_met.run(&feeds);
                    for idx in 0..cpu.len() {
                        let max_abs = cpu[idx]
                            .iter()
                            .zip(&met[idx])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        eprintln!(
                            "wave25 gdn_t4 seq={seq} ckpt={save_ckpt} out[{idx}] icb={icb_flag} max_abs={max_abs:.6e}"
                        );
                        assert!(
                            max_abs <= 1e-4,
                            "wave25 gdn_t4 seq={seq} ckpt={save_ckpt} out[{idx}] icb={icb_flag}: {max_abs}"
                        );
                    }
                }
            }
        }
    }

    // 2) rlx_gqa_block_attn_mma_d128 (sq=8 and sq=16, partial mask bias_mode=0 + empty tail partitions)
    {
        let _no_mps = rlx_ir::env::scoped("RLX_DISABLE_MPSGRAPH", "1");
        let _mma = rlx_ir::env::scoped("RLX_METAL_GQA_BLK_MMA", "1");
        let (b, nh, nkv, hd) = (1usize, 16usize, 2usize, 128usize);
        let factor = nh / nkv;
        for (sq, past_sk, blk_sk, sk_override) in [
            (8usize, 1536usize, 8usize, "24"),
            (16usize, 1536usize, 16usize, "24"),
            (8usize, 512usize, 1usize, "24"), // forces empty tail partition (k_start >= k_end)
        ] {
            let _sk = rlx_ir::env::scoped("RLX_METAL_GQA_BLK_SK", sk_override);
            let total = past_sk + blk_sk;
            let q: Vec<f32> = (0..b * sq * nh * hd)
                .map(|i| ((i as f32) * 0.013).sin() * 0.35)
                .collect();
            let pk: Vec<f32> = (0..b * past_sk * nkv * hd)
                .map(|i| ((i as f32) * 0.019).cos() * 0.35)
                .collect();
            let bk: Vec<f32> = (0..b * blk_sk * nkv * hd)
                .map(|i| ((i as f32) * 0.029).sin() * 0.35)
                .collect();
            let pv: Vec<f32> = (0..b * past_sk * nkv * hd)
                .map(|i| ((i as f32) * 0.017).sin() * 0.45)
                .collect();
            let bv: Vec<f32> = (0..b * blk_sk * nkv * hd)
                .map(|i| ((i as f32) * 0.031).cos() * 0.45)
                .collect();
            // Partial mask with full BK=16 masked stretches and partial-tile gaps
            let mv: Vec<f32> = (0..total)
                .map(|i| {
                    if i < (past_sk / 2) || (i >= past_sk && (i - past_sk) < blk_sk) || (i >= 100 && i < 105) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();

            let mut g = Graph::new(&format!("wave25_gqa_mma_sq{sq}_t{total}"));
            let qn = g.input("q", Shape::new(&[b, sq, nh * hd], f));
            let pkn = g.input("pk", Shape::new(&[b, past_sk, nkv * hd], f));
            let bkn = g.input("bk", Shape::new(&[b, blk_sk, nkv * hd], f));
            let pvn = g.input("pv", Shape::new(&[b, past_sk, nkv * hd], f));
            let bvn = g.input("bv", Shape::new(&[b, blk_sk, nkv * hd], f));
            let k_all = g.add_node(
                Op::Concat { axis: 1 },
                vec![pkn, bkn],
                Shape::new(&[b, total, nkv * hd], f),
            );
            let v_all = g.add_node(
                Op::Concat { axis: 1 },
                vec![pvn, bvn],
                Shape::new(&[b, total, nkv * hd], f),
            );
            let rep = |gr: &mut Graph, src: NodeId| {
                let r1 = gr.add_node(
                    Op::Reshape {
                        new_shape: vec![b as i64, total as i64, nkv as i64, 1, hd as i64],
                    },
                    vec![src],
                    Shape::new(&[b, total, nkv, 1, hd], f),
                );
                let ex = gr.add_node(
                    Op::Expand {
                        target_shape: vec![
                            b as i64,
                            total as i64,
                            nkv as i64,
                            factor as i64,
                            hd as i64,
                        ],
                    },
                    vec![r1],
                    Shape::new(&[b, total, nkv, factor, hd], f),
                );
                gr.add_node(
                    Op::Reshape {
                        new_shape: vec![b as i64, total as i64, (nh * hd) as i64],
                    },
                    vec![ex],
                    Shape::new(&[b, total, nh * hd], f),
                )
            };
            let k_rep = rep(&mut g, k_all);
            let v_rep = rep(&mut g, v_all);
            let mn = g.input("m", Shape::new(&[b, total], f));
            let out = g.add_node(
                Op::Attention {
                    num_heads: nh,
                    head_dim: hd,
                    v_head_dim: None,
                    mask_kind: MaskKind::Custom,
                    score_scale: None,
                    attn_logit_softcap: None,
                },
                vec![qn, k_rep, v_rep, mn],
                Shape::new(&[b, sq, nh * hd], f),
            );
            g.set_outputs(vec![out]);

            let cpu = Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[
                    ("q", &q),
                    ("pk", &pk),
                    ("bk", &bk),
                    ("pv", &pv),
                    ("bv", &bv),
                    ("m", &mv),
                ])
                .remove(0);

            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let met = Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[
                        ("q", &q),
                        ("pk", &pk),
                        ("bk", &bk),
                        ("pv", &pv),
                        ("bv", &bv),
                        ("m", &mv),
                    ])
                    .remove(0);
                let max_abs = cpu
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "wave25 gqa_mma sq={sq} total={total} icb={icb_flag} max_abs={max_abs:.6e}"
                );
                assert!(
                    max_abs <= 5e-3,
                    "wave25 gqa_mma sq={sq} total={total} icb={icb_flag}: {max_abs} > 5e-3"
                );
            }
        }
    }

    // 3 & 4) q5k_mm_f16_m8_k4 (n=256, 259) and q6k_mm_f16_m8 (n=16384)
    {
        let (m, k) = (8usize, 2048usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).cos() * 0.3)
            .collect();
        for (scheme, ggml, n, label) in [
            (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, 256usize, "Q5K_256"),
            (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, 259usize, "Q5K_259"),
            (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, 16384usize, "Q6K_16384"),
        ] {
            let w_row: Vec<f32> = (0..n * k)
                .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.005)
                .collect();
            let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
            let mut g = Graph::new(&format!("wave25_{label}"));
            let x_in = g.input("x", Shape::new(&[m, k], f));
            let w_p = g.param("w", Shape::new(&[packed.len()], DType::U8));
            let y = g.add_node(
                Op::DequantMatMul { scheme },
                vec![x_in, w_p],
                Shape::new(&[m, n], f),
            );
            g.set_outputs(vec![y]);
            let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
            c_cpu.set_param_typed("w", &packed, DType::U8);
            let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
            let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = (5e-3 * (1.0 + peak)).min(5e-3);

            let mut direct: Option<Vec<f32>> = None;
            for icb_flag in ["0", "1"] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
                let mut c_met = Session::new(Device::Metal).compile(g.clone());
                c_met.set_param_typed("w", &packed, DType::U8);
                let met = c_met.run(&[("x", x.as_slice())]).remove(0);
                let max_abs = cpu
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("wave25 {label} icb={icb_flag} max_abs={max_abs:.6e} (tol={tol:.6e})");
                assert!(
                    max_abs <= tol,
                    "wave25 {label} icb={icb_flag}: {max_abs} > {tol}"
                );
                if let Some(ref d0) = direct {
                    let d_abs = d0
                        .iter()
                        .zip(&met)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(d_abs <= 1e-6, "wave25 {label} icb vs direct {d_abs}");
                } else {
                    direct = Some(met);
                }
            }
        }
    }

    // 5) iq4_xs_mm_grouped_gate_up_swiglu_m8_sg (m=64, k=2048, inter=512, e=256) with 64-bit header load
    {
        let _reuse = rlx_ir::env::scoped("RLX_METAL_MOE_ROUTE_REUSE", "1");
        let (m, k, inter, out_n, e) = (64usize, 2048usize, 512usize, 256usize, 256usize);
        let synth_iq4xs = |rows_per_e: usize, cols: usize, seed: u32| -> Vec<u8> {
            let nb = cols / 256;
            let row_bytes = nb * 136;
            let mut out = vec![0u8; e * rows_per_e * row_bytes];
            for (i, b) in out.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(seed).wrapping_add(17) & 0xff) as u8;
            }
            for blk_idx in 0..(e * rows_per_e * nb) {
                let off = blk_idx * 136;
                let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
                out[off] = d[0];
                out[off + 1] = d[1];
            }
            out
        };
        let synth_q4k = |rows_per_e: usize, cols: usize| -> Vec<u8> {
            let nb = cols / 256;
            let row_bytes = nb * 144;
            let mut out = vec![0u8; e * rows_per_e * row_bytes];
            for (i, b) in out.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(53).wrapping_add(29) & 0xff) as u8;
            }
            for blk_idx in 0..(e * rows_per_e * nb) {
                let off = blk_idx * 144;
                let d = half::f16::from_f32(0.003).to_le_bytes();
                let dmin = half::f16::from_f32(0.001).to_le_bytes();
                out[off] = d[0];
                out[off + 1] = d[1];
                out[off + 2] = dmin[0];
                out[off + 3] = dmin[1];
            }
            out
        };
        let wg = synth_iq4xs(inter, k, 37);
        let wu = synth_iq4xs(inter, k, 71);
        let wd = synth_q4k(out_n, inter);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let mut e_idx = Vec::with_capacity(m);
        for r in 0..m {
            let val = if r < 10 {
                r as f32
            } else if r < 30 {
                (20 + (r - 10) / 2) as f32
            } else if r < 42 {
                (40 + (r - 30) / 4) as f32
            } else if r < 47 {
                50.0f32
            } else {
                (60 + r) as f32
            };
            e_idx.push(val);
        }
        let mut g = Graph::new("wave25_moe_iq4xs_gate_up_swiglu");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m, inter], f),
        );
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![act, wd_p, e_in],
            Shape::new(&[m, out_n], f),
        );
        g.set_outputs(vec![act, down]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wu", &wu, DType::U8);
        c_cpu.set_param_typed("wd", &wd, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);
        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            c_met.set_param_typed("wd", &wd, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);
            for idx in 0..2 {
                let peak = cpu[idx].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 1e-3 * (1.0 + peak);
                let max_abs = cpu[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("wave25 moe_iq4xs out[{idx}] icb={icb_flag} max_abs={max_abs:.6e}");
                assert!(
                    max_abs <= tol,
                    "wave25 moe_iq4xs out[{idx}] icb={icb_flag}: {max_abs} > {tol}"
                );
            }
        }
    }
}

#[test]
fn wave28_q8_0_m8_k4_and_sk_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    for (m, k, n) in [(8usize, 2048usize, 512usize), (8usize, 2048usize, 32usize)] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 251) as f32 - 125.0) * 0.004)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 199) as f32 - 99.0) * 0.008)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8");

        let mut g = Graph::new("wave28_q8_m8_k4");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &packed, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 5e-3 * (1.0 + peak);
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("wave28_q8_m8_k4 m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs:.6e} tol={tol:.6e}");
            assert!(
                max_abs <= tol,
                "wave28_q8_m8_k4 m={m} k={k} n={n} icb={icb_flag}: {max_abs} > {tol}"
            );
        }
    }
}

#[test]
fn wave28_llada2_gate_flat_odd_experts_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    register_gate_for_test();
    let _fuse = rlx_ir::env::scoped("RLX_METAL_FUSE_GATE_SOFTMAX", "1");

    let (rows, num_experts, top_k) = (8usize, 100usize, 8usize);
    let logits: Vec<f32> = (0..rows * num_experts)
        .map(|i| (((i * 43 + 11) % 211) as f32 - 105.0) * 0.05)
        .collect();

    let mut g = Graph::new("wave28_llada2_flat_odd");
    let lin = g.input("logits", Shape::new(&[rows, num_experts], DType::F32));
    let soft = g.add_node(
        Op::Softmax { axis: -1 },
        vec![lin],
        Shape::new(&[rows, num_experts], DType::F32),
    );
    let attrs = gate_attrs(1, 1, top_k as u32, 2.5, num_experts as u32);
    let gate = g.add_node(
        Op::Custom {
            name: GATE_OP_NAME.to_string(),
            num_inputs: 2,
            attrs,
        },
        vec![soft, soft],
        Shape::new(&[rows, top_k * 2], DType::F32),
    );
    g.set_outputs(vec![gate]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    let cpu = c_cpu.run(&[("logits", &logits)]).remove(0);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        let met = c_met.run(&[("logits", &logits)]).remove(0);
        let max_abs = cpu
            .iter()
            .zip(&met)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("wave28_llada2_flat_odd icb={icb_flag}: max_abs={max_abs:.6e}");
        assert!(
            max_abs < 1e-5,
            "wave28_llada2_flat_odd icb={icb_flag}: max_abs={max_abs}"
        );
    }
}

#[test]
fn wave33_sdpa_verify_m8_h4_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (b, heads, kv_heads, hd, sk) = (1usize, 16usize, 2usize, 256usize, 1544usize);
    for (sq, mask_kind, label) in [
        (8usize, MaskKind::Bias, "seq8_bias"),
        (8usize, MaskKind::Causal, "seq8_causal"),
        (4usize, MaskKind::Bias, "seq4_bias"),
        (4usize, MaskKind::Causal, "seq4_causal"),
    ] {
        let q: Vec<f32> = (0..b * sq * heads * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let k: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.023).cos() * 0.35)
            .collect();
        let v: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.029).sin() * 0.45)
            .collect();

        let mut g = Graph::new(&format!("wave33_sdpa_h4_{label}"));
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let mut mask_data = Vec::new();
        let inputs = if mask_kind == MaskKind::Bias {
            mask_data = vec![-1e9f32; b * heads * sq * sk];
            for hi in 0..heads {
                for qi in 0..sq {
                    if hi == 0 && qi + 1 == sq {
                        continue;
                    }
                    for ki in 1200..=(1500 + qi * 8).min(sk - 1) {
                        mask_data[(hi * sq + qi) * sk + ki] = 0.0;
                    }
                }
            }
            let mn = g.input("m", Shape::new(&[b, heads, sq, sk], DType::F32));
            vec![qn, kn, vn, mn]
        } else {
            vec![qn, kn, vn]
        };
        let out = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind,
                score_scale: None,
                attn_logit_softcap: None,
            },
            inputs,
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![out]);

        let cpu = if mask_kind == MaskKind::Bias {
            Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                .remove(0)
        } else {
            Session::new(Device::Cpu)
                .compile(g.clone())
                .run(&[("q", &q), ("k", &k), ("v", &v)])
                .remove(0)
        };

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let h2_ref = {
                let _h4_off = rlx_ir::env::scoped("RLX_METAL_SDPA_VERIFY_H4", "0");
                if mask_kind == MaskKind::Bias {
                    Session::new(Device::Metal)
                        .compile(g.clone())
                        .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                        .remove(0)
                } else {
                    Session::new(Device::Metal)
                        .compile(g.clone())
                        .run(&[("q", &q), ("k", &k), ("v", &v)])
                        .remove(0)
                }
            };
            let h4_out = if mask_kind == MaskKind::Bias {
                Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                    .remove(0)
            } else {
                Session::new(Device::Metal)
                    .compile(g.clone())
                    .run(&[("q", &q), ("k", &k), ("v", &v)])
                    .remove(0)
            };
            assert!(h4_out.iter().all(|v| v.is_finite()), "{label} icb={icb_flag}: non-finite");
            let diff_cpu = cpu.iter().zip(&h4_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let diff_h2 = h2_ref.iter().zip(&h4_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("wave33_sdpa_h4 {label} icb={icb_flag}: diff_cpu={diff_cpu:.6e} diff_h2={diff_h2:.6e}");
            assert!(diff_cpu < 1e-3, "{label} icb={icb_flag}: diff_cpu={diff_cpu}");
            assert!(diff_h2 < 1e-3, "{label} icb={icb_flag}: diff_h2={diff_h2}");
        }
    }
}

#[test]
fn wave34_q8_0_m8_k4_and_multi_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    for (m, k, n) in [
        (8usize, 2048usize, 512usize),
        (8usize, 4096usize, 2048usize),
        (8usize, 512usize, 2048usize),
        (8usize, 2048usize, 32usize),
    ] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 251) as f32 - 125.0) * 0.004)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 199) as f32 - 99.0) * 0.008)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize q8");

        let mut g = Graph::new("wave34_q8_m8_k4_single");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            for (sk_flag, max_n) in [("0", "128"), ("1", "128"), ("1", "512")] {
                let _sk = rlx_ir::env::scoped("RLX_Q8_SK", sk_flag);
                let _maxn = rlx_ir::env::scoped("RLX_Q8_SK_MAX_N", max_n);
                let mut c_met = Session::new(Device::Metal).compile(g.clone());
                c_met.set_param_typed("w", &packed, DType::U8);
                let met = c_met.run(&[("x", x.as_slice())]).remove(0);
                assert!(
                    met.iter().all(|v| v.is_finite()),
                    "wave34_q8_single non-finite m={m} k={k} n={n} icb={icb_flag} sk={sk_flag} max_n={max_n}"
                );
                let max_abs = cpu
                    .iter()
                    .zip(&met)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "wave34_q8_single m={m} k={k} n={n} icb={icb_flag} sk={sk_flag} max_n={max_n}: max_abs={max_abs:.6e} tol={tol:.6e}"
                );
                assert!(
                    max_abs <= tol,
                    "wave34_q8_single m={m} k={k} n={n} icb={icb_flag} sk={sk_flag} max_n={max_n}: {max_abs} > {tol}"
                );
            }
        }
    }

    // Multi-projection Q8_0 graph sharing input x (tests q8_0_multi_f16_m8_k4 & _sk).
    let (m, k) = (8usize, 2048usize);
    let ns = [512usize, 512usize, 256usize];
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 23 + 5) % 211) as f32 - 105.0) * 0.007)
        .collect();
    let mut packed_weights = Vec::new();
    let mut gm = Graph::new("wave34_q8_m8_k4_multi");
    let xm = gm.input("x", Shape::new(&[m, k], DType::F32));
    let mut outs = Vec::new();
    for (idx, &n) in ns.iter().enumerate() {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * (31 + idx * 6) + 11 + idx) % 241) as f32 - 120.0) * 0.004)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q8_0).expect("quantize multi q8");
        let w = gm.param(&format!("w{idx}"), Shape::new(&[packed.len()], DType::U8));
        packed_weights.push((format!("w{idx}"), packed));
        let y = gm.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![xm, w],
            Shape::new(&[m, n], DType::F32),
        );
        outs.push(y);
    }
    gm.set_outputs(outs);

    let mut c_cpu = Session::new(Device::Cpu).compile(gm.clone());
    for (name, bytes) in &packed_weights {
        c_cpu.set_param_typed(name, bytes, DType::U8);
    }
    let cpu_outs = c_cpu.run(&[("x", x.as_slice())]);

    let _multi = rlx_ir::env::scoped("RLX_Q8_MULTI", "1");
    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let _sk = rlx_ir::env::scoped("RLX_Q8_SK", "1");
    for max_n in ["128", "4096"] {
        let _maxn = rlx_ir::env::scoped("RLX_Q8_SK_MAX_N", max_n);
        let mut c_met = Session::new(Device::Metal).compile(gm.clone());
        for (name, bytes) in &packed_weights {
            c_met.set_param_typed(name, bytes, DType::U8);
        }
        let met_outs = c_met.run(&[("x", x.as_slice())]);
        for (idx, (cpu, met)) in cpu_outs.iter().zip(&met_outs).enumerate() {
            assert!(
                met.iter().all(|v| v.is_finite()),
                "wave34_q8_multi out[{idx}] max_n={max_n}: non-finite"
            );
            let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = 5e-3 * (1.0 + peak);
            let max_abs = cpu
                .iter()
                .zip(met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("wave34_q8_multi out[{idx}] n={} max_n={max_n}: max_abs={max_abs:.6e} tol={tol:.6e}", ns[idx]);
            assert!(
                max_abs <= tol,
                "wave34_q8_multi out[{idx}] max_n={max_n}: {max_abs} > {tol}"
            );
        }
    }
}

#[test]
fn wave34_1_q5k_m8_k4_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _wide_min = rlx_ir::env::scoped("RLX_METAL_KQUANT_WIDE_MIN", "16384");
    for (m, k, n) in [
        (8usize, 2048usize, 4096usize),
        (8usize, 2048usize, 8192usize),
        (5usize, 2048usize, 257usize),
    ] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * 29 + 13) % 247) as f32 - 123.0) * 0.004)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 7) % 197) as f32 - 98.0) * 0.008)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q5K).expect("quantize q5k");

        let mut g = Graph::new("wave34_1_q5k_m8_k4");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ5K,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &packed, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            assert!(
                met.iter().all(|v| v.is_finite()),
                "wave34_1_q5k m={m} k={k} n={n} icb={icb_flag}: non-finite"
            );
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave34_1_q5k m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs:.6e} tol={tol:.6e}"
            );
            assert!(
                max_abs <= tol,
                "wave34_1_q5k m={m} k={k} n={n} icb={icb_flag}: {max_abs} > {tol}"
            );
        }
    }
}

#[test]
fn wave35_q5k_wide_and_q6k_bn64_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");

    // 1. Q5_K wide path (default wide_min=4096 for GgufQ5K -> q5k_mm_f16_m8).
    for (m, k, n) in [(8usize, 2048usize, 4096usize), (5usize, 2048usize, 8192usize)] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * 29 + 13) % 247) as f32 - 123.0) * 0.004)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 7) % 197) as f32 - 98.0) * 0.008)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q5K).expect("quantize q5k");

        let mut g = Graph::new("wave35_q5k_wide");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ5K,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &packed, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            assert!(
                met.iter().all(|v| v.is_finite()),
                "wave35_q5k_wide m={m} k={k} n={n} icb={icb_flag}: non-finite"
            );
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave35_q5k_wide m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs:.6e} tol={tol:.6e}"
            );
            assert!(
                max_abs <= tol,
                "wave35_q5k_wide m={m} k={k} n={n} icb={icb_flag}: {max_abs} > {tol}"
            );
        }
    }

    // 2. Q6_K BN=64 wide path (including non-64-aligned odd N=16419).
    let _wide_min = rlx_ir::env::scoped("RLX_METAL_KQUANT_WIDE_MIN", "16384");
    for (m, k, n) in [(8usize, 512usize, 16384usize), (5usize, 512usize, 16419usize)] {
        let w_row: Vec<f32> = (0..n * k)
            .map(|i| (((i * 37 + 11) % 239) as f32 - 119.0) * 0.004)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 5) % 193) as f32 - 96.0) * 0.008)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q6K).expect("quantize q6k");

        let mut g = Graph::new("wave35_q6k_bn64");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ6K,
            },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("w", &packed, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            assert!(
                met.iter().all(|v| v.is_finite()),
                "wave35_q6k_bn64 m={m} k={k} n={n} icb={icb_flag}: non-finite"
            );
            let max_abs = cpu
                .iter()
                .zip(&met)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave35_q6k_bn64 m={m} k={k} n={n} icb={icb_flag}: max_abs={max_abs:.6e} tol={tol:.6e}"
            );
            assert!(
                max_abs <= tol,
                "wave35_q6k_bn64 m={m} k={k} n={n} icb={icb_flag}: {max_abs} > {tol}"
            );
        }
    }
}

#[test]
fn wave35b_gdn_lazy_ring_fused3_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let f = DType::F32;
    let (nk, nv, n) = (2usize, 4usize, 128usize);
    let key_dim = nk * n;
    let val_dim = nv * n;
    let conv_dim = 2 * key_dim + val_dim;
    let seq = 8usize;
    let conv_slots = 32usize;
    let ring_slots = 24usize;
    let ring_stride = 2 * nv * n + nv;

    // 1. Reference graph: stacked checkpoint GdnLazyFused3.
    let mut g_ref = Graph::new("wave35b_gdn_ckpt_ref");
    let rx = g_ref.input("x", Shape::new(&[1, seq, conv_dim], f));
    let rconv_in = g_ref.input("conv_in", Shape::new(&[1, 3, conv_dim], f));
    let rconv_w = g_ref.param("conv_w", Shape::new(&[conv_dim, 4], f));
    let ralpha = g_ref.input("alpha", Shape::new(&[seq, nv], f));
    let rbeta = g_ref.input("beta", Shape::new(&[seq, nv], f));
    let rssm_a = g_ref.param("ssm_a", Shape::new(&[nv], f));
    let rdt_bias = g_ref.param("dt_bias", Shape::new(&[nv], f));
    let rscan = g_ref.input("scan_state", Shape::new(&[1, nv, n, n], f));
    let rones = g_ref.param("l2_ones", Shape::new(&[n], f));
    let rzeros = g_ref.param("l2_zeros", Shape::new(&[n], f));
    let rinv = g_ref.param("gdn.q_l2.inv_sqrt_n", Shape::new(&[1], f));

    let rw2 = g_ref.add_node(
        Op::Reshape {
            new_shape: vec![conv_dim as i64, 4],
        },
        vec![rconv_w],
        Shape::new(&[conv_dim, 4], f),
    );
    let rpadded = g_ref.add_node(
        Op::Concat { axis: 1 },
        vec![rconv_in, rx],
        Shape::new(&[1, 3 + seq, conv_dim], f),
    );
    let mut racc: Option<NodeId> = None;
    for j in 0..4usize {
        let tap = g_ref.add_node(
            Op::Narrow {
                axis: 1,
                start: j,
                len: 1,
            },
            vec![rw2],
            Shape::new(&[conv_dim, 1], f),
        );
        let tap3 = g_ref.add_node(
            Op::Reshape {
                new_shape: vec![1, 1, conv_dim as i64],
            },
            vec![tap],
            Shape::new(&[1, 1, conv_dim], f),
        );
        let sl = g_ref.add_node(
            Op::Narrow {
                axis: 1,
                start: j,
                len: seq,
            },
            vec![rpadded],
            Shape::new(&[1, seq, conv_dim], f),
        );
        let term = g_ref.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![sl, tap3],
            Shape::new(&[1, seq, conv_dim], f),
        );
        racc = Some(match racc {
            Some(a) => g_ref.add_node(
                Op::Binary(BinaryOp::Add),
                vec![a, term],
                Shape::new(&[1, seq, conv_dim], f),
            ),
            None => term,
        });
    }
    let rsilu = g_ref.add_node(
        Op::Activation(Activation::Silu),
        vec![racc.unwrap()],
        Shape::new(&[1, seq, conv_dim], f),
    );
    let rq_p = g_ref.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: key_dim,
        },
        vec![rsilu],
        Shape::new(&[1, seq, key_dim], f),
    );
    let rk_p = g_ref.add_node(
        Op::Narrow {
            axis: 2,
            start: key_dim,
            len: key_dim,
        },
        vec![rsilu],
        Shape::new(&[1, seq, key_dim], f),
    );
    let rv_p = g_ref.add_node(
        Op::Narrow {
            axis: 2,
            start: 2 * key_dim,
            len: val_dim,
        },
        vec![rsilu],
        Shape::new(&[1, seq, val_dim], f),
    );
    let l2 = |g: &mut Graph, inp: NodeId, o: NodeId, z: NodeId, inv_n: NodeId| {
        let r = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nk as i64, n as i64],
            },
            vec![inp],
            Shape::new(&[1, seq, nk, n], f),
        );
        let rn = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![r, o, z],
            Shape::new(&[1, seq, nk, n], f),
        );
        g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![rn, inv_n],
            Shape::new(&[1, seq, nk, n], f),
        )
    };
    let rq_l2 = l2(&mut g_ref, rq_p, rones, rzeros, rinv);
    let rk_l2 = l2(&mut g_ref, rk_p, rones, rzeros, rinv);
    let rq_rep = g_ref.add_node(
        Op::Concat { axis: 2 },
        vec![rq_l2; nv / nk],
        Shape::new(&[1, seq, nv, n], f),
    );
    let rk_rep = g_ref.add_node(
        Op::Concat { axis: 2 },
        vec![rk_l2; nv / nk],
        Shape::new(&[1, seq, nv, n], f),
    );
    let rv4 = g_ref.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64, n as i64],
        },
        vec![rv_p],
        Shape::new(&[1, seq, nv, n], f),
    );
    let rbiased = g_ref.add_node(
        Op::Binary(BinaryOp::Add),
        vec![ralpha, rdt_bias],
        Shape::new(&[seq, nv], f),
    );
    let rsp = g_ref.add_node(
        Op::Activation(Activation::Softplus),
        vec![rbiased],
        Shape::new(&[seq, nv], f),
    );
    let rg_raw = g_ref.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![rssm_a, rsp],
        Shape::new(&[seq, nv], f),
    );
    let rb_raw = g_ref.add_node(
        Op::Activation(Activation::Sigmoid),
        vec![rbeta],
        Shape::new(&[seq, nv], f),
    );
    let rg = g_ref.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64],
        },
        vec![rg_raw],
        Shape::new(&[1, seq, nv], f),
    );
    let rb = g_ref.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64],
        },
        vec![rb_raw],
        Shape::new(&[1, seq, nv], f),
    );
    let out_elems = seq * nv * n;
    let ckpt_elems = out_elems * n;
    let rpacked = g_ref.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state: true,
            gate_per_channel: false,
        },
        vec![rq_rep, rk_rep, rv4, rg, rb, rscan],
        Shape::new(&[out_elems + ckpt_elems], f),
    );
    g_ref.set_outputs(vec![rpacked, rpadded]);

    // 2. Test graph: deferred lazy ring GdnLazyRingFused3.
    let mut g_ring = Graph::new("wave35b_gdn_lazy_ring");
    let lx = g_ring.input("x", Shape::new(&[1, seq, conv_dim], f));
    let lconv_ring = g_ring.input("conv_in", Shape::new(&[1, conv_slots, conv_dim], f));
    let lconv_w = g_ring.param("conv_w", Shape::new(&[conv_dim, 4], f));
    let lalpha = g_ring.input("alpha", Shape::new(&[seq, nv], f));
    let lbeta = g_ring.input("beta", Shape::new(&[seq, nv], f));
    let lssm_a = g_ring.param("ssm_a", Shape::new(&[nv], f));
    let ldt_bias = g_ring.param("dt_bias", Shape::new(&[nv], f));
    let lscan = g_ring.input("scan_state", Shape::new(&[1, nv, n, n], f));
    let lring = g_ring.input("gdn_ring", Shape::new(&[ring_slots, ring_stride], f));
    let lctrl = g_ring.input("gdn_ring_ctrl", Shape::new(&[5], f));
    let lones = g_ring.param("l2_ones", Shape::new(&[n], f));
    let lzeros = g_ring.param("l2_zeros", Shape::new(&[n], f));
    let linv = g_ring.param("gdn.q_l2.inv_sqrt_n", Shape::new(&[1], f));

    let mut conv_attrs = Vec::with_capacity(24);
    conv_attrs.extend_from_slice(&(seq as u32).to_le_bytes());
    conv_attrs.extend_from_slice(&(conv_dim as u32).to_le_bytes());
    conv_attrs.extend_from_slice(&4u32.to_le_bytes());
    conv_attrs.extend_from_slice(&1u32.to_le_bytes());
    conv_attrs.extend_from_slice(&0u32.to_le_bytes()); // apply_silu = false
    conv_attrs.extend_from_slice(&(conv_slots as u32).to_le_bytes());
    let lconv = g_ring.add_node(
        Op::Custom {
            name: rlx_metal::qwen4_prep::OP_QWEN4_CARRIED_CONV1D_RING.to_string(),
            num_inputs: 4,
            attrs: conv_attrs,
        },
        vec![lx, lconv_ring, lconv_w, lctrl],
        Shape::new(&[1, seq, conv_dim], f),
    );
    let lsilu = g_ring.add_node(
        Op::Activation(Activation::Silu),
        vec![lconv],
        Shape::new(&[1, seq, conv_dim], f),
    );
    let lq_p = g_ring.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: key_dim,
        },
        vec![lsilu],
        Shape::new(&[1, seq, key_dim], f),
    );
    let lk_p = g_ring.add_node(
        Op::Narrow {
            axis: 2,
            start: key_dim,
            len: key_dim,
        },
        vec![lsilu],
        Shape::new(&[1, seq, key_dim], f),
    );
    let lv_p = g_ring.add_node(
        Op::Narrow {
            axis: 2,
            start: 2 * key_dim,
            len: val_dim,
        },
        vec![lsilu],
        Shape::new(&[1, seq, val_dim], f),
    );
    let lq_l2 = l2(&mut g_ring, lq_p, lones, lzeros, linv);
    let lk_l2 = l2(&mut g_ring, lk_p, lones, lzeros, linv);
    let lq_rep = g_ring.add_node(
        Op::Concat { axis: 2 },
        vec![lq_l2; nv / nk],
        Shape::new(&[1, seq, nv, n], f),
    );
    let lk_rep = g_ring.add_node(
        Op::Concat { axis: 2 },
        vec![lk_l2; nv / nk],
        Shape::new(&[1, seq, nv, n], f),
    );
    let lv4 = g_ring.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64, n as i64],
        },
        vec![lv_p],
        Shape::new(&[1, seq, nv, n], f),
    );
    let lbiased = g_ring.add_node(
        Op::Binary(BinaryOp::Add),
        vec![lalpha, ldt_bias],
        Shape::new(&[seq, nv], f),
    );
    let lsp = g_ring.add_node(
        Op::Activation(Activation::Softplus),
        vec![lbiased],
        Shape::new(&[seq, nv], f),
    );
    let lg_raw = g_ring.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![lssm_a, lsp],
        Shape::new(&[seq, nv], f),
    );
    let lb_raw = g_ring.add_node(
        Op::Activation(Activation::Sigmoid),
        vec![lbeta],
        Shape::new(&[seq, nv], f),
    );
    let lg = g_ring.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64],
        },
        vec![lg_raw],
        Shape::new(&[1, seq, nv], f),
    );
    let lb = g_ring.add_node(
        Op::Reshape {
            new_shape: vec![1, seq as i64, nv as i64],
        },
        vec![lb_raw],
        Shape::new(&[1, seq, nv], f),
    );
    let mut lazy_attrs = Vec::with_capacity(12);
    lazy_attrs.extend_from_slice(&(n as u32).to_le_bytes());
    lazy_attrs.extend_from_slice(&0u32.to_le_bytes());
    lazy_attrs.extend_from_slice(&(ring_slots as u32).to_le_bytes());
    let ly = g_ring.add_node(
        Op::Custom {
            name: rlx_metal::qwen4_prep::OP_QWEN4_GDN_LAZY.to_string(),
            num_inputs: 8,
            attrs: lazy_attrs,
        },
        vec![lq_rep, lk_rep, lv4, lg, lb, lscan, lring, lctrl],
        Shape::new(&[1, seq, nv, n], f),
    );
    g_ring.set_outputs(vec![ly]);

    let matches = rlx_metal::qwen4_prep::pure_ir_match(&g_ring);
    assert_eq!(matches.gdn_lazy_ring_fused3.len(), 1);
    assert!(rlx_metal::qwen4_prep::graph_has_icb_native_gdn(
        &rlx_metal::qwen4_prep::lower_qwen4_pure_ir(g_ring.clone())
    ));

    let cw_v: Vec<f32> = (0..conv_dim * 4)
        .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let ssm_a_v: Vec<f32> = (0..nv).map(|i| -0.08 * (i as f32 + 1.0)).collect();
    let dt_b_v: Vec<f32> = (0..nv).map(|i| 0.1 * (i as f32 - 1.5)).collect();
    let ones_v = vec![1.0f32; n];
    let zeros_v = vec![0.0f32; n];
    let inv_v = vec![1.0f32 / (n as f32).sqrt()];
    let init_conv: Vec<f32> = (0..3 * conv_dim)
        .map(|i| (((i * 11 + 1) % 37) as f32 - 18.0) * 0.03)
        .collect();
    let init_scan: Vec<f32> = (0..nv * n * n)
        .map(|i| (((i * 3 + 1) % 53) as f32 - 26.0) * 0.004)
        .collect();

    let commits = [8usize, 3, 5, 1, 7, 8];
    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_ref = Session::new(Device::Metal).compile(g_ref.clone());
        c_ref.set_param("conv_w", &cw_v);
        c_ref.set_param("ssm_a", &ssm_a_v);
        c_ref.set_param("dt_bias", &dt_b_v);
        c_ref.set_param("l2_ones", &ones_v);
        c_ref.set_param("l2_zeros", &zeros_v);
        c_ref.set_param("gdn.q_l2.inv_sqrt_n", &inv_v);

        let mut c_ring = Session::new(Device::Metal).compile(g_ring.clone());
        c_ring.set_param("conv_w", &cw_v);
        c_ring.set_param("ssm_a", &ssm_a_v);
        c_ring.set_param("dt_bias", &dt_b_v);
        c_ring.set_param("l2_ones", &ones_v);
        c_ring.set_param("l2_zeros", &zeros_v);
        c_ring.set_param("gdn.q_l2.inv_sqrt_n", &inv_v);

        let mut conv_ring_init = vec![0.0f32; conv_slots * conv_dim];
        conv_ring_init[..init_conv.len()].copy_from_slice(&init_conv);
        assert!(c_ring.bind_gpu_handle("conv_in", &conv_ring_init));
        assert!(c_ring.bind_gpu_handle("scan_state", &init_scan));
        assert!(c_ring.bind_gpu_handle("gdn_ring", &vec![0.0f32; ring_slots * ring_stride]));

        let mut ref_conv = init_conv.clone();
        let mut ref_scan = init_scan.clone();
        let mut state_base = 0usize;
        let mut unflushed = 0usize;
        let mut conv_write = 3usize;
        let flush_at = ring_slots.saturating_sub(seq * 2).max(1);

        for (step, &commit) in commits.iter().enumerate() {
            let x_v: Vec<f32> = (0..seq * conv_dim)
                .map(|i| (((i * 7 + step * 13 + 3) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let a_v: Vec<f32> = (0..seq * nv)
                .map(|i| (((i * 13 + step * 5 + 7) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let b_v: Vec<f32> = (0..seq * nv)
                .map(|i| (((i * 17 + step * 3 + 9) % 23) as f32 - 11.0) * 0.06)
                .collect();

            let ref_outs = c_ref.run(&[
                ("x", &x_v),
                ("conv_in", &ref_conv),
                ("alpha", &a_v),
                ("beta", &b_v),
                ("scan_state", &ref_scan),
            ]);
            let ref_y = &ref_outs[0][..out_elems];
            let ref_ckpts = &ref_outs[0][out_elems..];
            let ref_padded = &ref_outs[1];

            let replay_start = state_base;
            let replay_count = unflushed;
            let write_start = (state_base + unflushed) % ring_slots;
            let flush = usize::from(unflushed >= flush_at);
            let ctrl = [
                replay_start as f32,
                replay_count as f32,
                write_start as f32,
                flush as f32,
                conv_write as f32,
            ];
            let ring_outs = c_ring.run(&[
                ("x", &x_v),
                ("alpha", &a_v),
                ("beta", &b_v),
                ("gdn_ring_ctrl", &ctrl),
            ]);
            let max_abs = ref_y
                .iter()
                .zip(&ring_outs[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave35b_gdn_lazy_ring step={step} commit={commit} flush={flush} icb={icb_flag}: max_abs={max_abs:.6e}"
            );
            assert!(
                max_abs <= 1e-4,
                "wave35b_gdn_lazy_ring step={step} flush={flush} icb={icb_flag}: {max_abs} > 1e-4"
            );

            if flush != 0 {
                state_base = write_start;
                unflushed = 0;
            }
            unflushed += commit;
            conv_write = (conv_write + commit) % conv_slots;

            let scan_len = nv * n * n;
            let ck_start = (commit - 1) * scan_len;
            ref_scan.copy_from_slice(&ref_ckpts[ck_start..ck_start + scan_len]);
            let conv_start = commit * conv_dim;
            ref_conv.copy_from_slice(&ref_padded[conv_start..conv_start + 3 * conv_dim]);
        }
    }
}

#[test]
fn wave35b_q8_0_gate_up_swiglu_m8_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
    let f = DType::F32;
    let (m, k, n) = (8usize, 2048usize, 512usize);

    let w_gate_row: Vec<f32> = (0..n * k)
        .map(|i| (((i * 31 + 7) % 241) as f32 - 120.0) * 0.004)
        .collect();
    let w_up_row: Vec<f32> = (0..n * k)
        .map(|i| (((i * 19 + 11) % 233) as f32 - 116.0) * 0.004)
        .collect();
    let w_other_row: Vec<f32> = (0..64 * k)
        .map(|i| (((i * 13 + 3) % 199) as f32 - 99.0) * 0.004)
        .collect();
    let x_v: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 5) % 193) as f32 - 96.0) * 0.008)
        .collect();

    let pg = rlx_gguf::quantize(&w_gate_row, rlx_gguf::GgmlType::Q8_0).expect("q8_0 gate");
    let pu = rlx_gguf::quantize(&w_up_row, rlx_gguf::GgmlType::Q8_0).expect("q8_0 up");
    let po = rlx_gguf::quantize(&w_other_row, rlx_gguf::GgmlType::Q8_0).expect("q8_0 other");

    // Mirror moe.rs ordering: gate_shexp + up_shexp BEFORE an intervening matmul, then Silu*Mul AFTER it.
    let mut g = Graph::new("wave35b_q8_gate_up_swiglu_m8");
    let x_in = g.input("x", Shape::new(&[m, k], f));
    let wg = g.param("wg", Shape::new(&[pg.len()], DType::U8));
    let wu = g.param("wu", Shape::new(&[pu.len()], DType::U8));
    let wo = g.param("wo", Shape::new(&[po.len()], DType::U8));

    let g_lin = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, wg],
        Shape::new(&[m, n], f),
    );
    let u_lin = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, wu],
        Shape::new(&[m, n], f),
    );
    let router_logits = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, wo],
        Shape::new(&[m, 64], f),
    );
    let g_silu = g.add_node(
        Op::Activation(Activation::Silu),
        vec![g_lin],
        Shape::new(&[m, n], f),
    );
    let sh_mul = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![g_silu, u_lin],
        Shape::new(&[m, n], f),
    );
    g.set_outputs(vec![sh_mul, router_logits]);

    // Verify fusion actually fired on the Metal thunk schedule.
    let exe = rlx_metal::backend::MetalExecutable::compile(g.clone());
    assert!(
        exe.thunk_names().contains(&"q8_0_gate_up_swiglu_m8"),
        "expected Q8_0GateUpSwiGluM8 fusion across intervening op; got {:?}",
        exe.thunk_names()
    );

    let ref_out = {
        let _off = rlx_ir::env::scoped("RLX_Q8_GATE_UP_FUSE", "0");
        let mut c_unfused = Session::new(Device::Metal).compile(g.clone());
        c_unfused.set_param_typed("wg", &pg, DType::U8);
        c_unfused.set_param_typed("wu", &pu, DType::U8);
        c_unfused.set_param_typed("wo", &po, DType::U8);
        c_unfused.run(&[("x", &x_v)])
    };

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_fused = Session::new(Device::Metal).compile(g.clone());
        c_fused.set_param_typed("wg", &pg, DType::U8);
        c_fused.set_param_typed("wu", &pu, DType::U8);
        c_fused.set_param_typed("wo", &po, DType::U8);
        let out = c_fused.run(&[("x", &x_v)]);
        let max_sh = ref_out[0]
            .iter()
            .zip(&out[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_r = ref_out[1]
            .iter()
            .zip(&out[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "wave35b_q8_gate_up_swiglu_m8 icb={icb_flag}: max_sh={max_sh:.6e} max_router={max_r:.6e}"
        );
        assert!(max_sh <= 1e-4, "icb={icb_flag}: max_sh={max_sh} > 1e-4");
        assert_eq!(max_r, 0.0);
    }
}

#[test]
fn wave37d_q8_swiglu_n6144_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");

    // Fused q8_0_mm_gate_up_swiglu_m8 at n=6144 (DFlash2 FFN shape).
    let (m, k, n) = (8usize, 2048usize, 6144usize);
    let wg_f: Vec<f32> = (0..n * k)
        .map(|i| (((i * 23 + 5) % 199) as f32 - 99.0) * 0.004)
        .collect();
    let wu_f: Vec<f32> = (0..n * k)
        .map(|i| (((i * 31 + 7) % 193) as f32 - 96.0) * 0.004)
        .collect();
    let x_v: Vec<f32> = (0..m * k)
        .map(|i| (((i * 19 + 3) % 181) as f32 - 90.0) * 0.01)
        .collect();
    let pg = rlx_gguf::quantize(&wg_f, rlx_gguf::GgmlType::Q8_0).expect("q8_0 gate");
    let pu = rlx_gguf::quantize(&wu_f, rlx_gguf::GgmlType::Q8_0).expect("q8_0 up");

    let mut g = Graph::new("wave37d_q8_swiglu_n6144");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let wg = g.param("wg", Shape::new(&[pg.len()], DType::U8));
    let wu = g.param("wu", Shape::new(&[pu.len()], DType::U8));
    let g_lin = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, wg],
        Shape::new(&[m, n], DType::F32),
    );
    let u_lin = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, wu],
        Shape::new(&[m, n], DType::F32),
    );
    let g_silu = g.add_node(
        Op::Activation(Activation::Silu),
        vec![g_lin],
        Shape::new(&[m, n], DType::F32),
    );
    let out_node = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![g_silu, u_lin],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![out_node]);

    let exe = rlx_metal::backend::MetalExecutable::compile(g.clone());
    assert!(
        exe.thunk_names().contains(&"q8_0_gate_up_swiglu_m8"),
        "expected q8_0_gate_up_swiglu_m8 for n={n}, got {:?}",
        exe.thunk_names()
    );

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param_typed("wg", &pg, DType::U8);
    c_cpu.set_param_typed("wu", &pu, DType::U8);
    let cpu = c_cpu.run(&[("x", &x_v)]).remove(0);
    let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let tol = 2e-3 * (1.0 + peak);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        c_met.set_param_typed("wg", &pg, DType::U8);
        c_met.set_param_typed("wu", &pu, DType::U8);
        let met = c_met.run(&[("x", &x_v)]).remove(0);
        let max_abs = cpu
            .iter()
            .zip(&met)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("wave37d_q8_swiglu_n6144 icb={icb_flag}: max_abs={max_abs:.6e}");
        assert!(
            max_abs <= tol,
            "wave37d_q8_swiglu_n6144 icb={icb_flag}: {max_abs} > {tol}"
        );
    }
}

#[test]
fn wave38a_q5k_q8a_repack_match_cpu() {
    let f = DType::F32;
    for &(m, k, n) in &[(4usize, 2048usize, 4096usize), (8, 2048, 4096), (4, 512, 260)] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
            .collect();
        let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q5K).expect("q5k");

        let mut g = Graph::new("wave38a_q5k_q8a");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let w_in = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ5K,
            },
            vec![x_sum, w_in],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y]);
        let z_zeros = vec![0u8; m * k * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("z", &z_zeros, DType::F32);
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        let met_q8a = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _q8a = rlx_ir::env::scoped("RLX_METAL_Q5K_Q8A", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };
        let met_orig = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _q8a = rlx_ir::env::scoped("RLX_METAL_Q5K_Q8A", "0");
            let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };

        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_vs_cpu = cpu
            .iter()
            .zip(&met_q8a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_vs_orig = met_orig
            .iter()
            .zip(&met_q8a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol_cpu = 3e-3 * (1.0 + peak);
        let tol_orig = 2e-3 * (1.0 + peak);
        eprintln!(
            "wave38a_q5k_q8a m={m} k={k} n={n}: peak={peak:.4} vs_cpu={max_vs_cpu:.6e} vs_orig={max_vs_orig:.6e}"
        );
        assert!(
            max_vs_cpu <= tol_cpu,
            "m={m} k={k} n={n}: vs_cpu {max_vs_cpu} > {tol_cpu}"
        );
        assert!(
            max_vs_orig <= tol_orig,
            "m={m} k={k} n={n}: vs_orig {max_vs_orig} > {tol_orig}"
        );
    }
}

#[test]
fn wave38a_q6k_head1b_argmax_exact() {
    let f = DType::F32;
    let (k, n) = (512usize, 65536usize);
    let nb = k / 256;
    let mut w_bytes = Vec::with_capacity(n * nb * 210);
    for row in 0..n {
        for b in 0..nb {
            let mut blk = [0u8; 210];
            for (i, byte) in blk[..208].iter_mut().enumerate() {
                *byte = (((i as u32)
                    .wrapping_mul(37)
                    .wrapping_add(((row * nb + b) as u32).wrapping_mul(101)))
                    & 0xff) as u8;
            }
            blk[208..210].copy_from_slice(
                &half::f16::from_f32(0.002 * (((row + b) % 5) as f32 + 1.0)).to_le_bytes(),
            );
            w_bytes.extend_from_slice(&blk);
        }
    }

    // Plant 3 competing near-tie columns per row (r in 0..8) inside the SAME strided TG+lane
    // (10+r, 2058+r, 4106+r), testing both top-2 TG tracking and exact FP32 Q6_K rescore.
    let set_q6k_block = |dst: &mut [u8], subblock: usize, scale_i8: i8, q6_val: u8, d_f16: f32| {
        dst[..192].fill(0);
        // Encode q6=32 (0 weight) everywhere first: q4=0, q2=2 -> 0 | (2<<4) = 32 -> 0xAA in qh.
        dst[128..192].fill(0xAA);
        dst[192..208].fill(0);
        dst[208..210].copy_from_slice(&half::f16::from_f32(d_f16).to_le_bytes());

        // Set the 32 elements of `subblock` (0..7) -> qgrp = subblock & 3, ip = subblock >> 2.
        let ip = subblock >> 2;
        let qgrp = subblock & 3;
        dst[192 + ip * 8 + qgrp * 2] = scale_i8 as u8;
        dst[192 + ip * 8 + qgrp * 2 + 1] = scale_i8 as u8;
        let lo4 = q6_val & 0x0F;
        let hi2 = (q6_val >> 4) & 0x03;
        let qh_shift = 2 * qgrp;
        for l in 0..32 {
            let ql_idx = ip * 64 + (qgrp & 1) * 32 + l;
            if qgrp >= 2 {
                dst[ql_idx] = (dst[ql_idx] & 0x0F) | (lo4 << 4);
            } else {
                dst[ql_idx] = (dst[ql_idx] & 0xF0) | lo4;
            }
            let qh_idx = 128 + ip * 32 + l;
            let mask = 0x03u8 << qh_shift;
            dst[qh_idx] = (dst[qh_idx] & !mask) | (hi2 << qh_shift);
        }
    };

    for r in 0..8usize {
        let blk_idx = r / 4;
        let sb = (r % 4) * 2;
        let c0 = 10 + r;
        let c1 = 2058 + r;
        let c2 = 4106 + r;
        for &(col, qv, extra) in &[(c0, 62u8, 0u8), (c1, 63u8, 1u8), (c2, 60u8, 0u8)] {
            let base = (col * nb + blk_idx) * 210;
            let other = (col * nb + (1 - blk_idx)) * 210;
            set_q6k_block(&mut w_bytes[other..other + 210], 0, 0, 32, 0.01);
            set_q6k_block(&mut w_bytes[base..base + 210], sb, 120, qv, 0.02);
            if extra == 0 && col == c0 {
                // Keep c0 just slightly below c1 by tweaking first byte's hi nibble slightly via qv=62 vs 63.
            }
        }
    }

    for m in [1usize, 8usize] {
        let mut x = vec![0.0f32; m * k];
        for r in 0..m {
            let k_start = r * 64;
            for j in 0..k {
                x[r * k + j] = if (k_start..k_start + 32).contains(&j) {
                    1.0
                } else {
                    0.02 * ((j as f32) * 0.13).cos()
                };
            }
        }

        let mut g = Graph::new(&format!("wave38a_head1b_m{m}"));
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let w_in = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let logits = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ6K,
            },
            vec![x_sum, w_in],
            Shape::new(&[m, n], f),
        );
        let idx = g.add_node(Op::TopK { k: 1 }, vec![logits], Shape::new(&[m, 1], f));
        g.set_outputs(vec![idx]);
        let z_zeros = vec![0u8; m * k * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("z", &z_zeros, DType::F32);
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let _h1b = rlx_ir::env::scoped("RLX_METAL_HEAD1B", "1");
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("z", &z_zeros, DType::F32);
            c_met.set_param_typed("w", &w_bytes, DType::U8);
            let met = c_met.run(&[("x", x.as_slice())]).remove(0);
            eprintln!("wave38a_head1b m={m} icb={icb_flag}: cpu={cpu:?} met={met:?}");
            assert_eq!(
                cpu, met,
                "wave38a_head1b m={m} icb={icb_flag} argmax mismatch"
            );
        }
    }
}

#[test]
fn wave50_q4k_af4h_repack_m1_and_m8_parity() {
    let f = DType::F32;
    for &(m, k, n) in &[(1usize, 2048usize, 4096usize), (4, 2048, 4096), (8, 2048, 4096), (8, 512, 260)] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
            .collect();
        let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q4K).expect("q4k");

        let mut g = Graph::new("wave50_q4k_af4h");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let w_in = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_sum, w_in],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y]);
        let z_zeros = vec![0u8; m * k * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("z", &z_zeros, DType::F32);
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        let met_af4h = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _af4h = rlx_ir::env::scoped("RLX_METAL_Q4K_AF4H", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };

        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_vs_cpu = cpu
            .iter()
            .zip(&met_af4h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in cpu.iter().zip(&met_af4h) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        let tol_cpu = if m == 1 {
            2e-3 * (1.0 + peak)
        } else {
            3e-3 * (1.0 + peak)
        };
        eprintln!(
            "wave50_q4k_af4h m={m} k={k} n={n}: peak={peak:.4} vs_cpu={max_vs_cpu:.6e} (tol={tol_cpu:.6e}) cos={cos:.8}"
        );
        assert!(cos > 0.99995, "wave50_q4k_af4h m={m} k={k} n={n} cos={cos}");
        assert!(
            max_vs_cpu <= tol_cpu,
            "wave50_q4k_af4h m={m} k={k} n={n} max_vs_cpu={max_vs_cpu} > tol={tol_cpu}"
        );
    }

    // Cold-DRAM ICB speed comparison: AF4H vs default Q4_K (F16_MMA=1) at m=1 and m=8 (k=2048, n=4096).
    let (k, n) = (2048usize, 4096usize);
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
        .collect();
    let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q4K).expect("q4k");
    let n_unique = 60usize; // ~270 MiB cold Q4_K, ~300 MiB AF4H
    let q4k_bytes_total = w_bytes.len() * n_unique;
    for &m in &[1usize, 8usize] {
        let mut g = Graph::new(format!("wave50_q4k_af4h_bench_m{m}"));
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let mut acc = None;
        for r in 0..n_unique {
            let w_in = g.param(format!("w{r}"), Shape::new(&[w_bytes.len()], DType::U8));
            let y = g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ4K,
                },
                vec![x_sum, w_in],
                Shape::new(&[m, n], f),
            );
            acc = Some(match acc {
                None => y,
                Some(a) => g.add_node(
                    Op::Binary(rlx_ir::op::BinaryOp::Add),
                    vec![a, y],
                    Shape::new(&[m, n], f),
                ),
            });
        }
        g.set_outputs(vec![acc.unwrap()]);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
            .collect();
        let z_zeros = vec![0u8; m * k * 4];
        for (label, af4h_on) in [("default_f16mma", "0"), ("af4h", "1")] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
            let _af4h = rlx_ir::env::scoped("RLX_METAL_Q4K_AF4H", af4h_on);
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            for r in 0..n_unique {
                s.set_param_typed(&format!("w{r}"), &w_bytes, DType::U8);
            }
            for _ in 0..3 {
                let _ = s.run(&[("x", x.as_slice())]);
            }
            let mut ts = Vec::new();
            for _ in 0..7 {
                let t0 = std::time::Instant::now();
                let out = s.run(&[("x", x.as_slice())]).remove(0);
                std::hint::black_box(&out);
                ts.push(t0.elapsed().as_secs_f64());
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_s = ts[ts.len() / 2];
            let op_ms = med_s * 1e3 / (n_unique as f64);
            let eff_gb_s = (q4k_bytes_total as f64) / med_s / 1e9;
            eprintln!(
                "wave50_bench m={m} {label:15}: total_ms={:.2} op_ms={op_ms:.4} eff_q4k_gb_s={eff_gb_s:.1}",
                med_s * 1e3
            );
        }
    }
}

#[test]
fn wave52_q5k_af5h_repack_m1_and_m8_parity() {
    let f = DType::F32;
    for &(m, k, n) in &[(1usize, 2048usize, 4096usize), (4, 2048, 4096), (8, 2048, 4096), (8, 512, 260)] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
            .collect();
        let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q5K).expect("q5k");

        let mut g = Graph::new("wave52_q5k_af5h");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let w_in = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ5K,
            },
            vec![x_sum, w_in],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y]);
        let z_zeros = vec![0u8; m * k * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("z", &z_zeros, DType::F32);
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        let met_af5h = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _af5h = rlx_ir::env::scoped("RLX_METAL_Q5K_AF5H", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };

        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_vs_cpu = cpu
            .iter()
            .zip(&met_af5h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in cpu.iter().zip(&met_af5h) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        let tol_cpu = if m == 1 {
            2e-3 * (1.0 + peak)
        } else {
            3e-3 * (1.0 + peak)
        };
        eprintln!(
            "wave52_q5k_af5h m={m} k={k} n={n}: peak={peak:.4} vs_cpu={max_vs_cpu:.6e} (tol={tol_cpu:.6e}) cos={cos:.8}"
        );
        assert!(cos > 0.99995, "wave52_q5k_af5h m={m} k={k} n={n} cos={cos}");
        assert!(
            max_vs_cpu <= tol_cpu,
            "wave52_q5k_af5h m={m} k={k} n={n} max_vs_cpu={max_vs_cpu} > tol={tol_cpu}"
        );
    }

    // Cold-DRAM ICB speed comparison: AF5H vs default Q5_K (F16_MMA=1) at m=1 and m=8
    // on both (2048, 4096) and real Qwen4 attn_qkv_gate shape (2048, 12288).
    for &(k, n, n_unique) in &[(2048usize, 4096usize, 60usize), (2048usize, 12288usize, 20usize)] {
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
            .collect();
        let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q5K).expect("q5k");
        let q5k_bytes_total = w_bytes.len() * n_unique;
        for &m in &[1usize, 8usize] {
            let mut g = Graph::new(format!("wave52_q5k_af5h_bench_m{m}_{n}"));
            let x_in = g.input("x", Shape::new(&[m, k], f));
            let z_in = g.param("z", Shape::new(&[m, k], f));
            let x_sum = g.add_node(
                Op::Binary(rlx_ir::op::BinaryOp::Add),
                vec![x_in, z_in],
                Shape::new(&[m, k], f),
            );
            let mut acc = None;
            for r in 0..n_unique {
                let w_in = g.param(format!("w{r}"), Shape::new(&[w_bytes.len()], DType::U8));
                let y = g.add_node(
                    Op::DequantMatMul {
                        scheme: QuantScheme::GgufQ5K,
                    },
                    vec![x_sum, w_in],
                    Shape::new(&[m, n], f),
                );
                acc = Some(match acc {
                    None => y,
                    Some(a) => g.add_node(
                        Op::Binary(rlx_ir::op::BinaryOp::Add),
                        vec![a, y],
                        Shape::new(&[m, n], f),
                    ),
                });
            }
            g.set_outputs(vec![acc.unwrap()]);
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
                .collect();
            let z_zeros = vec![0u8; m * k * 4];
            for (label, af5h_on) in [("default_f16mma", "0"), ("af5h", "1")] {
                let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
                let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
                let _af5h = rlx_ir::env::scoped("RLX_METAL_Q5K_AF5H", af5h_on);
                let mut s = Session::new(Device::Metal).compile(g.clone());
                s.set_param_typed("z", &z_zeros, DType::F32);
                for r in 0..n_unique {
                    s.set_param_typed(&format!("w{r}"), &w_bytes, DType::U8);
                }
                for _ in 0..3 {
                    let _ = s.run(&[("x", x.as_slice())]);
                }
                let mut ts = Vec::new();
                for _ in 0..7 {
                    let t0 = std::time::Instant::now();
                    let out = s.run(&[("x", x.as_slice())]).remove(0);
                    std::hint::black_box(&out);
                    ts.push(t0.elapsed().as_secs_f64());
                }
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med_s = ts[ts.len() / 2];
                let op_ms = med_s * 1e3 / (n_unique as f64);
                let eff_gb_s = (q5k_bytes_total as f64) / med_s / 1e9;
                eprintln!(
                    "wave52_bench n={n} m={m} {label:15}: total_ms={:.2} op_ms={op_ms:.4} eff_q5k_gb_s={eff_gb_s:.1}",
                    med_s * 1e3
                );
            }
        }
    }
}

#[test]
fn wave52b_hc_combine_rms_norm_mix_q8_bench() {
    let _guard = lock_env();
    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let (hc, d, n0, n1) = (4usize, 2048usize, 4usize, 256usize);
    let width = hc * d;
    let n_layers = 79usize; // matches real Qwen4 decode (79 calls/token)

    let res: Vec<f32> = (0..width).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
    let y: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.019).cos() * 0.4).collect();
    let inj_raw: Vec<f32> = (0..hc).map(|i| -0.6 + (i as f32) * 0.4).collect();
    let gamma: Vec<f32> = (0..width).map(|i| 0.8 + ((i % 37) as f32) * 0.01).collect();
    let w0_row: Vec<f32> = (0..n0 * width).map(|i| ((i as f32) * 0.007).sin() * 0.2).collect();
    let w1_row: Vec<f32> = (0..n1 * width).map(|i| ((i as f32) * 0.011).cos() * 0.2).collect();
    let w0_packed = rlx_gguf::quantize(&w0_row, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
    let w1_packed = rlx_gguf::quantize(&w1_row, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");

    let mut g = Graph::new("wave52b_hc_combine_bench");
    let res_in = g.input("res", Shape::new(&[1, 1, hc, d], DType::F32));
    let y_in = g.input("y", Shape::new(&[1, 1, d], DType::F32));
    let inj_in = g.input("inj", Shape::new(&[1, hc], DType::F32));
    let gamma_p = g.param("gamma", Shape::new(&[width], DType::F32));
    let mut outs = Vec::new();
    let mut cur_res = res_in;
    for l in 0..n_layers {
        let w0_p = g.param(format!("w0_{l}"), Shape::new(&[w0_packed.len()], DType::U8));
        let w1_p = g.param(format!("w1_{l}"), Shape::new(&[w1_packed.len()], DType::U8));
        let mut attrs = Vec::with_capacity(32);
        attrs.extend_from_slice(&(n0 as u32).to_le_bytes());
        attrs.extend_from_slice(&(n1 as u32).to_le_bytes());
        attrs.extend_from_slice(&(hc as u32).to_le_bytes());
        attrs.extend_from_slice(&(d as u32).to_le_bytes());
        attrs.extend_from_slice(&(1.0f32 / hc as f32).to_le_bytes());
        attrs.extend_from_slice(&1e-6f32.to_le_bytes());
        attrs.extend_from_slice(&0.0f32.to_le_bytes());
        attrs.extend_from_slice(&1u32.to_le_bytes()); // m
        let comb_out = g.add_node(
            Op::Custom {
                name: "rlx.metal.qwen4_hc_combine_rms_norm_mix".into(),
                num_inputs: 6,
                attrs: attrs.clone(),
            },
            vec![cur_res, y_in, inj_in, gamma_p, w0_p, w1_p],
            Shape::new(&[1, 1, hc, d], DType::F32),
        );
        cur_res = comb_out;
        if l + 1 == n_layers {
            outs.push(comb_out);
        }
    }
    g.set_outputs(outs);
    let gamma_bytes: Vec<u8> = gamma.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut s = Session::new(Device::Metal).compile(g);
    s.set_param_typed("gamma", &gamma_bytes, DType::F32);
    for l in 0..n_layers {
        s.set_param_typed(&format!("w0_{l}"), &w0_packed, DType::U8);
        s.set_param_typed(&format!("w1_{l}"), &w1_packed, DType::U8);
    }
    for _ in 0..3 {
        let _ = s.run(&[("res", res.as_slice()), ("y", y.as_slice()), ("inj", inj_raw.as_slice())]);
    }
    let mut ts = Vec::new();
    for _ in 0..7 {
        let t0 = std::time::Instant::now();
        let out = s.run(&[("res", res.as_slice()), ("y", y.as_slice()), ("inj", inj_raw.as_slice())]).remove(0);
        std::hint::black_box(&out);
        ts.push(t0.elapsed().as_secs_f64());
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_s = ts[ts.len() / 2];
    let bytes = ((w0_packed.len() + w1_packed.len()) * n_layers) as f64;
    eprintln!(
        "wave52b_hc_combine_bench 79x cold Q8_0 (n0=4,n1=256): total_ms={:.3} us_per_call={:.2} eff_gb_s={:.1}",
        med_s * 1e3,
        med_s * 1e6 / n_layers as f64,
        bytes / med_s / 1e9,
    );
}

#[test]
fn wave38b_q4k_q8a_repack_match_cpu() {
    let f = DType::F32;
    for &(m, k, n) in &[(4usize, 2048usize, 4096usize), (8, 2048, 4096), (4, 512, 260)] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.01)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.007)
            .collect();
        let w_bytes = rlx_gguf::quantize(&w_f32, rlx_gguf::GgmlType::Q4K).expect("q4k");

        let mut g = Graph::new("wave38b_q4k_q8a");
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let z_in = g.param("z", Shape::new(&[m, k], f));
        let x_sum = g.add_node(
            Op::Binary(rlx_ir::op::BinaryOp::Add),
            vec![x_in, z_in],
            Shape::new(&[m, k], f),
        );
        let w_in = g.param("w", Shape::new(&[w_bytes.len()], DType::U8));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_sum, w_in],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y]);
        let z_zeros = vec![0u8; m * k * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("z", &z_zeros, DType::F32);
        c_cpu.set_param_typed("w", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

        let met_q8a = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _q8a = rlx_ir::env::scoped("RLX_METAL_Q5K_Q8A", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };
        let met_orig = {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
            let _q8a = rlx_ir::env::scoped("RLX_METAL_Q5K_Q8A", "0");
            let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
            let mut s = Session::new(Device::Metal).compile(g.clone());
            s.set_param_typed("z", &z_zeros, DType::F32);
            s.set_param_typed("w", &w_bytes, DType::U8);
            s.run(&[("x", x.as_slice())]).remove(0)
        };

        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_vs_cpu = cpu
            .iter()
            .zip(&met_q8a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_vs_orig = met_orig
            .iter()
            .zip(&met_q8a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol_cpu = 3e-3 * (1.0 + peak);
        let tol_orig = 2e-3 * (1.0 + peak);
        eprintln!(
            "wave38b_q4k_q8a m={m} k={k} n={n}: peak={peak:.4} vs_cpu={max_vs_cpu:.6e} vs_orig={max_vs_orig:.6e}"
        );
        assert!(
            max_vs_cpu <= tol_cpu,
            "m={m} k={k} n={n}: vs_cpu {max_vs_cpu} > {tol_cpu}"
        );
        assert!(
            max_vs_orig <= tol_orig,
            "m={m} k={k} n={n}: vs_orig {max_vs_orig} > {tol_orig}"
        );
    }
}

#[test]
fn wave38c_hc_collapse_q6k_mma_match_scalar() {
    let _guard = lock_env();
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let (k, hc) = (256usize, 4usize);
    for &(m, d, dall_base, tol_scale) in &[
        (4usize, 2048usize, 2e-5f32, 5e-4f32),
        (8, 2048, 2e-5, 5e-4),
        (4, 260, 2e-5, 5e-4),
        (4, 2048, 0.002, 6e-3),
        (8, 2048, 0.002, 6e-3),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.55)
            .collect();
        let xn: Vec<f32> = (0..m * hc * d)
            .map(|i| ((i as f32) * 0.009).cos() * 0.5)
            .collect();
        let mut w_bytes = Vec::with_capacity(hc * d * 210);
        for b in 0..(hc * d) {
            let mut blk = vec![0u8; 210];
            for (i, byte) in blk[..208].iter_mut().enumerate() {
                *byte = ((i as u32)
                    .wrapping_mul(41)
                    .wrapping_add((b as u32).wrapping_mul(97))
                    & 0xff) as u8;
            }
            blk[208..210].copy_from_slice(
                &half::f16::from_f32(dall_base * ((b % 7) as f32 + 1.0)).to_le_bytes(),
            );
            w_bytes.extend_from_slice(&blk);
        }

        let mut g = Graph::new("wave38c_hc_collapse_q6k");
        let x_n = g.input("lo", Shape::new(&[m, k], DType::F32));
        let w_q = g.param("w_up", Shape::new(&[w_bytes.len()], DType::U8));
        let xn_n = g.input("xn", Shape::new(&[1, m, hc, d], DType::F32));
        let gate = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ6K,
            },
            vec![x_n, w_q],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![gate],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let xn_flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, (hc * d) as i64],
            },
            vec![xn_n],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let gated = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![xn_flat, sig],
            Shape::new(&[m, hc * d], DType::F32),
        );
        let gated4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, hc as i64, d as i64],
            },
            vec![gated],
            Shape::new(&[1, m, hc, d], DType::F32),
        );
        let mean = g.add_node(
            Op::Reduce {
                op: ReduceOp::Mean,
                axes: vec![2],
                keep_dim: false,
            },
            vec![gated4],
            Shape::new(&[1, m, d], DType::F32),
        );
        g.set_outputs(vec![mean]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("w_up", &w_bytes, DType::U8);
        let cpu = c_cpu.run(&[("lo", &x), ("xn", &xn)]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = tol_scale * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let scalar = {
                let _off = rlx_ir::env::scoped("RLX_METAL_HC_COLLAPSE_MMA", "0");
                let mut c = Session::new(Device::Metal).compile(g.clone());
                c.set_param_typed("w_up", &w_bytes, DType::U8);
                c.run(&[("lo", &x), ("xn", &xn)]).remove(0)
            };
            let mma = {
                let _on = rlx_ir::env::scoped("RLX_METAL_HC_COLLAPSE_MMA", "1");
                let mut c = Session::new(Device::Metal).compile(g.clone());
                c.set_param_typed("w_up", &w_bytes, DType::U8);
                c.run(&[("lo", &x), ("xn", &xn)]).remove(0)
            };
            let vs_cpu = cpu
                .iter()
                .zip(&mma)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let vs_scalar = scalar
                .iter()
                .zip(&mma)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wave38c_hc_collapse_q6k m={m} d={d} icb={icb_flag}: peak={peak:.4} vs_cpu={vs_cpu:.6e} vs_scalar={vs_scalar:.6e}"
            );
            assert!(vs_cpu <= tol, "m={m} d={d} icb={icb_flag}: vs_cpu={vs_cpu} > {tol}");
            assert!(vs_scalar <= tol, "m={m} d={d} icb={icb_flag}: vs_scalar={vs_scalar} > {tol}");
        }
    }
}

#[test]
fn wave38c_sdpa_verify_h4_m4_mask3_exact() {
    let _guard = lock_env();
    let (b, heads, kv_heads, hd, sk) = (1usize, 16usize, 2usize, 256usize, 1536usize);
    for &(sq, live_k) in &[(4usize, 39usize), (4, 263), (8, 263)] {
        let q: Vec<f32> = (0..b * sq * heads * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let k: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.023).cos() * 0.35)
            .collect();
        let v: Vec<f32> = (0..b * sk * kv_heads * hd)
            .map(|i| ((i as f32) * 0.029).sin() * 0.45)
            .collect();
        let mut mask_data = vec![-1e9f32; b * heads * sq * sk];
        for hi in 0..heads {
            for qi in 0..sq {
                let lim = (live_k + qi).min(sk);
                for ki in 0..lim {
                    mask_data[(hi * sq + qi) * sk + ki] = 0.0;
                }
            }
        }

        let mut g = Graph::new("wave38c_sdpa_mask3");
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let zq = g.param("zq", Shape::new(&[b, sq, heads * hd], DType::F32));
        let q_sum = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![qn, zq],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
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
            vec![q_sum, kn, vn, mn],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![out]);
        let z_bytes = vec![0u8; b * sq * heads * hd * 4];

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("zq", &z_bytes, DType::F32);
        let cpu = c_cpu
            .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
            .remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 3e-3 * (1.0 + peak);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let h4_out = {
                let mut c = Session::new(Device::Metal).compile(g.clone());
                c.set_param_typed("zq", &z_bytes, DType::F32);
                c.run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask_data)])
                    .remove(0)
            };
            assert!(h4_out.iter().all(|v| v.is_finite()), "sq={sq} live={live_k} icb={icb_flag}: non-finite");
            let vs_cpu = cpu
                .iter()
                .zip(&h4_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("wave38c_sdpa_mask3 sq={sq} live={live_k} icb={icb_flag}: peak={peak:.4} vs_cpu={vs_cpu:.6e}");
            assert!(vs_cpu <= tol, "sq={sq} live={live_k} icb={icb_flag}: vs_cpu={vs_cpu} > {tol}");
        }
    }
}

#[test]
fn wave39_f32w_f16_slab_router_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (k, n) = (2048usize, 257usize);
    // Deliberately non-F16-exact FP32 weights (matches Qwen4 router weights).
    let w_f32: Vec<f32> = (0..k * n)
        .map(|i| ((((i * 29 + 7) % 131) as f32 - 65.0) * 0.005) + 1.23e-5)
        .collect();
    for m in [4usize, 8usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let mut g = Graph::new(&format!("wave39_router_{m}"));
        let xin = g.input("x", Shape::new(&[m, k], DType::F32));
        let wp = g.param("w", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(Op::MatMul, vec![xin, wp], Shape::new(&[m, n], DType::F32));
        g.set_outputs(vec![y]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param("w", &w_f32);
        let cpu = c_cpu.run(&[("x", &x)]).remove(0);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 5e-3 * (1.0 + peak);

        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let off = {
            let _slab = rlx_ir::env::scoped("RLX_METAL_F32W_F16_SLAB", "0");
            let mut c = Session::new(Device::Metal).compile(g.clone());
            c.set_param("w", &w_f32);
            c.run(&[("x", &x)]).remove(0)
        };
        let on = {
            let _slab = rlx_ir::env::scoped("RLX_METAL_F32W_F16_SLAB", "1");
            let mut c = Session::new(Device::Metal).compile(g.clone());
            c.set_param("w", &w_f32);
            c.run(&[("x", &x)]).remove(0)
        };
        let vs_cpu = cpu.iter().zip(&on).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let vs_off = off.iter().zip(&on).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("wave39_router m={m}: peak={peak:.4} vs_cpu={vs_cpu:.6e} vs_off={vs_off:.6e}");
        assert!(vs_cpu <= tol, "m={m}: vs_cpu={vs_cpu} > {tol}");
        assert!(vs_off <= tol, "m={m}: vs_off={vs_off} > {tol}");
    }
}

#[test]
fn wave39_moe_fp16_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (k, inter, out_n, e) = (2048usize, 512usize, 2048usize, 16usize);
    let make_iq4xs = |seed: u32| -> Vec<u8> {
        let nb = k / 256;
        let mut out = vec![0u8; e * inter * nb * 136];
        for (i, b) in out.iter_mut().step_by(5).enumerate() {
            *b = ((i as u32).wrapping_mul(seed).wrapping_add(17) & 0xff) as u8;
        }
        for blk_idx in 0..(e * inter * nb) {
            let off = blk_idx * 136;
            let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
        }
        out
    };
    let wg = make_iq4xs(37);
    let wu = make_iq4xs(71);
    let wd = {
        let nb = inter / 256;
        let mut out = vec![0u8; e * out_n * nb * 144];
        for (i, b) in out.iter_mut().step_by(5).enumerate() {
            *b = ((i as u32).wrapping_mul(53).wrapping_add(29) & 0xff) as u8;
        }
        for blk_idx in 0..(e * out_n * nb) {
            let off = blk_idx * 144;
            let d = half::f16::from_f32(0.003).to_le_bytes();
            let dmin = half::f16::from_f32(0.001).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
            out[off + 2] = dmin[0];
            out[off + 3] = dmin[1];
        }
        out
    };

    // Exercises len == 1 (m=8), len == 2 (m=32 across e=16), and len >= 3 (m=64 across e=16).
    for m in [8usize, 32usize, 64usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 101) as f32 - 50.0) * 0.015)
            .collect();
        let e_idx: Vec<f32> = (0..m).map(|r| (r % e) as f32).collect();

        let f = DType::F32;
        let mut g = Graph::new(&format!("wave39_moe_fp16_{m}"));
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param("wu", Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m, inter], f),
        );
        let silu = g.add_node(Op::Activation(Activation::Silu), vec![gate], Shape::new(&[m, inter], f));
        let act = g.add_node(Op::Binary(BinaryOp::Mul), vec![silu, up], Shape::new(&[m, inter], f));
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![act, wd_p, e_in],
            Shape::new(&[m, out_n], f),
        );
        g.set_outputs(vec![act, down]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wu", &wu, DType::U8);
        c_cpu.set_param_typed("wd", &wd, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);

        for icb_flag in ["0", "1"] {
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wu", &wu, DType::U8);
            c_met.set_param_typed("wd", &wd, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);
            for idx in 0..2 {
                let peak = cpu[idx].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = 3e-3 * (1.0 + peak);
                let max_abs = cpu[idx]
                    .iter()
                    .zip(&met[idx])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("wave39_moe m={m} out={idx} icb={icb_flag}: peak={peak:.4} max_abs={max_abs:.6e}");
                assert!(max_abs <= tol, "m={m} out={idx} icb={icb_flag}: max_abs={max_abs} > {tol}");
            }
        }
    }
}

#[test]
fn wave55_moe_out_of_range_expert_skip_parity() {
    use rlx_ir::{DType, Graph, Op, QuantScheme, Shape};
    use rlx_runtime::{Device, Session};

    let e = 8usize;
    let k = 256usize;
    let n = 64usize;
    let nb = k / 256;

    let wg: Vec<u8> = {
        let mut out = vec![0u8; e * n * nb * 136];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(37).wrapping_add(11) & 0xff) as u8;
        }
        for blk_idx in 0..(e * n * nb) {
            let off = blk_idx * 136;
            let d = half::f16::from_f32(0.004).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
        }
        out
    };
    let wd: Vec<u8> = {
        let mut out = vec![0u8; e * n * nb * 144];
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(53).wrapping_add(29) & 0xff) as u8;
        }
        for blk_idx in 0..(e * n * nb) {
            let off = blk_idx * 144;
            let d = half::f16::from_f32(0.003).to_le_bytes();
            let dmin = half::f16::from_f32(0.001).to_le_bytes();
            out[off] = d[0];
            out[off + 1] = d[1];
            out[off + 2] = dmin[0];
            out[off + 3] = dmin[1];
        }
        out
    };

    for m in [1usize, 8usize, 64usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 101) as f32 - 50.0) * 0.015)
            .collect();
        // Half in-range, half out-of-range (e == num_experts, junk bucket).
        let e_idx: Vec<f32> = (0..m)
            .map(|r| if r % 2 == 0 { (r % e) as f32 } else { e as f32 })
            .collect();

        let f = DType::F32;
        let mut g = Graph::new(&format!("wave55_oor_{m}"));
        let x_in = g.input("x", Shape::new(&[m, k], f));
        let e_in = g.input("e", Shape::new(&[m], f));
        let wg_p = g.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
        let y_iq = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m, n], f),
        );
        let y_q4k = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_in, wd_p, e_in],
            Shape::new(&[m, n], f),
        );
        g.set_outputs(vec![y_iq, y_q4k]);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
        c_cpu.set_param_typed("wg", &wg, DType::U8);
        c_cpu.set_param_typed("wd", &wd, DType::U8);
        let cpu = c_cpu.run(&[("x", &x), ("e", &e_idx)]);

        for &(bm16_flag, icb_flag) in &[("0", "0"), ("0", "1"), ("1", "1")] {
            let _bm16 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", bm16_flag);
            let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            c_met.set_param_typed("wg", &wg, DType::U8);
            c_met.set_param_typed("wd", &wd, DType::U8);
            let met = c_met.run(&[("x", &x), ("e", &e_idx)]);
            for out_i in 0..2 {
                assert!(
                    met[out_i].iter().all(|v| v.is_finite()),
                    "non-finite value at m={m} out={out_i} bm16={bm16_flag} icb={icb_flag}"
                );
                for r in (0..m).step_by(2) {
                    let row_cpu = &cpu[out_i][r * n..(r + 1) * n];
                    let row_met = &met[out_i][r * n..(r + 1) * n];
                    let peak = row_cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let tol = 3e-3 * (1.0 + peak);
                    let max_abs = row_cpu
                        .iter()
                        .zip(row_met)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_abs <= tol,
                        "m={m} r={r} out={out_i} bm16={bm16_flag} icb={icb_flag}: max_abs={max_abs} > {tol}"
                    );
                }
            }
        }
    }
}

#[test]
fn wave56_icb_activation_inplace_and_gather_axis_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        64 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );

    // 1. Verify all four thunks compile into ONE single ICB segment (not split!).
    let (outer, axis_dim, num_idx, trailing) = (2u32, 5u32, 3u32, 7u32);
    let table_len = (outer * axis_dim * trailing) as usize;
    let idx_len = num_idx as usize;
    let dst_len = (outer * num_idx * trailing) as usize;
    let act_len = 37usize; // intentionally non-multiple-of-32/4 to exercise tail guards
    let table_off = 0usize;
    let idx_off = 4096usize;
    let dst_off = 8192usize;
    let sig_off = 12288usize;
    let sp_off = 16384usize;
    let ga_off = 20480usize;

    let table_vals: Vec<f32> = (0..table_len).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let idx_vals: Vec<f32> = vec![4.0, 1.0, 3.0];
    let x_vals: Vec<f32> = (0..act_len).map(|i| (i as f32 - 18.0) * 0.17).collect();

    let thunks = vec![
        Thunk::GatherAxis {
            table: table_off,
            idx: idx_off,
            dst: dst_off,
            outer,
            axis_dim,
            num_idx,
            trailing,
        },
        Thunk::ActivationInPlace {
            data: sig_off,
            len: act_len as u32,
            act: Activation::Sigmoid,
            dt: rlx_metal::thunk::HalfFlag::F32,
        },
        Thunk::ActivationInPlace {
            data: sp_off,
            len: act_len as u32,
            act: Activation::Softplus,
            dt: rlx_metal::thunk::HalfFlag::F32,
        },
        Thunk::ActivationInPlace {
            data: ga_off,
            len: act_len as u32,
            act: Activation::GeluApprox,
            dt: rlx_metal::thunk::HalfFlag::F32,
        },
    ];

    let _icb_on = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let segs = icb::compile_segments(&thunks, &arena, Some(&arena), &dev.device);
    assert_eq!(
        segs.len(),
        1,
        "expected Sigmoid + Softplus + GeluApprox + GatherAxis in 1 ICB segment, got {}",
        segs.len()
    );
    assert_eq!(segs[0].segment.command_count, 4);

    // Execute the compiled ICB segment on Metal and check against CPU ref.
    let write_f32 = |off: usize, vals: &[f32]| unsafe {
        let p = (arena.contents() as *mut u8).add(off) as *mut f32;
        std::ptr::copy_nonoverlapping(vals.as_ptr(), p, vals.len());
    };
    let read_f32 = |off: usize, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        unsafe {
            let p = (arena.contents() as *const u8).add(off) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), n);
        }
        out
    };

    write_f32(table_off, &table_vals);
    write_f32(idx_off, &idx_vals);
    write_f32(dst_off, &vec![-999.0f32; dst_len]);
    write_f32(sig_off, &x_vals);
    write_f32(sp_off, &x_vals);
    write_f32(ga_off, &x_vals);

    let queue = dev.device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    segs[0].segment.execute_on(enc, &arena, Some(&arena));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // CPU reference for GatherAxis.
    let mut ref_dst = vec![0.0f32; dst_len];
    for o in 0..outer as usize {
        for k in 0..idx_len {
            let row = idx_vals[k] as usize;
            for t in 0..trailing as usize {
                ref_dst[(o * idx_len + k) * trailing as usize + t] =
                    table_vals[(o * axis_dim as usize + row) * trailing as usize + t];
            }
        }
    }
    let got_dst = read_f32(dst_off, dst_len);
    let max_gather = ref_dst
        .iter()
        .zip(&got_dst)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(max_gather, 0.0, "GatherAxis ICB mismatch: {max_gather}");

    // CPU reference for Sigmoid, Softplus, GeluApprox.
    let got_sig = read_f32(sig_off, act_len);
    let got_sp = read_f32(sp_off, act_len);
    let got_ga = read_f32(ga_off, act_len);
    let (mut max_sig, mut max_sp, mut max_ga) = (0.0f32, 0.0f32, 0.0f32);
    for (i, &x) in x_vals.iter().enumerate() {
        let ref_sig = 1.0f32 / (1.0f32 + (-x).exp());
        let ref_sp = (1.0f32 + x.exp()).ln();
        let c = (2.0f32 / std::f32::consts::PI).sqrt();
        let ref_ga = 0.5f32 * x * (1.0f32 + (c * (x + 0.044715f32 * x * x * x)).tanh());
        max_sig = max_sig.max((got_sig[i] - ref_sig).abs());
        max_sp = max_sp.max((got_sp[i] - ref_sp).abs());
        max_ga = max_ga.max((got_ga[i] - ref_ga).abs());
    }
    eprintln!("wave56_icb: max_gather={max_gather:.3e} max_sig={max_sig:.3e} max_sp={max_sp:.3e} max_ga={max_ga:.3e}");
    assert!(max_sig < 1e-5, "Sigmoid ICB mismatch: {max_sig}");
    assert!(max_sp < 1e-5, "Softplus ICB mismatch: {max_sp}");
    assert!(max_ga < 1e-5, "GeluApprox ICB mismatch: {max_ga}");

    // Also verify end-to-end Graph parity (ICB=1 vs ICB=0) for Gather(axis=1) + Sigmoid + Softplus + GeluApprox.
    // Use a multiple-of-4 length here because the direct out-of-place `gelu_approx_out` path asserts vec4 len.
    let g_act_len = 36usize;
    let gx_vals: Vec<f32> = (0..g_act_len).map(|i| (i as f32 - 18.0) * 0.17).collect();
    let mut g = Graph::new("wave56_icb_graph");
    let tbl_in = g.input(
        "tbl",
        Shape::new(&[outer as usize, axis_dim as usize, trailing as usize], DType::F32),
    );
    let idx_in = g.input("idx", Shape::new(&[idx_len], DType::F32));
    let x_in = g.input("x", Shape::new(&[g_act_len], DType::F32));
    let gathered = g.add_node(
        Op::Gather { axis: 1 },
        vec![tbl_in, idx_in],
        Shape::new(&[outer as usize, idx_len, trailing as usize], DType::F32),
    );
    let s = g.add_node(
        Op::Activation(Activation::Sigmoid),
        vec![x_in],
        Shape::new(&[g_act_len], DType::F32),
    );
    let sp = g.add_node(
        Op::Activation(Activation::Softplus),
        vec![s],
        Shape::new(&[g_act_len], DType::F32),
    );
    let ga = g.add_node(
        Op::Activation(Activation::GeluApprox),
        vec![sp],
        Shape::new(&[g_act_len], DType::F32),
    );
    g.set_outputs(vec![gathered, ga]);

    let run_with = |icb_flag: &str| {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut sess = Session::new(Device::Metal).compile(g.clone());
        sess.run(&[("tbl", &table_vals), ("idx", &idx_vals), ("x", &gx_vals)])
    };
    let out_direct = run_with("0");
    let out_icb = run_with("1");
    for k in 0..2 {
        let d = out_direct[k]
            .iter()
            .zip(&out_icb[k])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d < 1e-5, "graph out[{k}] icb vs direct diff={d}");
    }
}

#[test]
fn wave57_hazard_io_and_hc_mix_m1_split_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    // 1. Verify RLX_METAL_HC_MIX_M1_SPLIT=1 matches CPU and SPLIT=0 on m=1 (ICB=0 and ICB=1).
    let (m, hc, d, n0, n1) = (1usize, 4usize, 2048usize, 256usize, 4usize);
    let wf0: Vec<f32> = (0..n0 * hc * d)
        .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.005)
        .collect();
    let wf1: Vec<f32> = (0..n1 * hc * d)
        .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.006)
        .collect();
    let w0_bytes = rlx_gguf::quantize(&wf0, rlx_gguf::GgmlType::Q8_0).expect("q8 w0");
    let w1_bytes = rlx_gguf::quantize(&wf1, rlx_gguf::GgmlType::Q8_0).expect("q8 w1");
    let gamma_vals: Vec<f32> = (0..hc * d)
        .map(|i| 0.8 + 0.4 * ((i as f32) * 0.003).sin())
        .collect();
    let ones_vals = vec![1.0f32; d];
    let zeros_vals = vec![0.0f32; d];
    let res_vals: Vec<f32> = (0..m * hc * d)
        .map(|i| ((i as f32) * 0.007).sin() * 0.5)
        .collect();
    let y_vals: Vec<f32> = (0..m * d)
        .map(|i| ((i as f32) * 0.013).cos() * 0.4)
        .collect();
    let inj_vals: Vec<f32> = (0..m * hc)
        .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 1.2)
        .collect();

    let mut g = Graph::new("wave57_hc_mix_m1_split");
    let res = g.input("res", Shape::new(&[1, m, hc, d], DType::F32));
    let y = g.input("y", Shape::new(&[1, m, d], DType::F32));
    let inj_raw = g.input("inj_raw", Shape::new(&[m, hc], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[hc * d], DType::F32));
    let ones = g.param("ones", Shape::new(&[d], DType::F32));
    let zeros = g.param("zeros", Shape::new(&[d], DType::F32));
    let w0 = g.param("w0", Shape::new(&[w0_bytes.len()], DType::U8));
    let w1 = g.param("w1", Shape::new(&[w1_bytes.len()], DType::U8));
    let inv_hc = g.add_node(
        Op::Constant {
            data: 0.25f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let two = g.add_node(
        Op::Constant {
            data: 2.0f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let inj_s = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![inj_raw, inv_hc],
        Shape::new(&[m, hc], DType::F32),
    );
    let inj_sig = g.add_node(
        Op::Activation(Activation::Sigmoid),
        vec![inj_s],
        Shape::new(&[m, hc], DType::F32),
    );
    let inj = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![inj_sig, two],
        Shape::new(&[m, hc], DType::F32),
    );
    let w4 = g.add_node(
        Op::Reshape {
            new_shape: vec![1, m as i64, hc as i64, 1],
        },
        vec![inj],
        Shape::new(&[1, m, hc, 1], DType::F32),
    );
    let y4 = g.add_node(
        Op::Reshape {
            new_shape: vec![1, m as i64, 1, d as i64],
        },
        vec![y],
        Shape::new(&[1, m, 1, d], DType::F32),
    );
    let placed = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![y4, w4],
        Shape::new(&[1, m, hc, d], DType::F32),
    );
    let comb = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![res, placed],
        Shape::new(&[1, m, hc, d], DType::F32),
    );
    let flat = g.add_node(
        Op::Reshape {
            new_shape: vec![m as i64, hc as i64, d as i64],
        },
        vec![comb],
        Shape::new(&[m, hc, d], DType::F32),
    );
    let normed = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-6,
        },
        vec![flat, ones, zeros],
        Shape::new(&[m, hc, d], DType::F32),
    );
    let g2 = g.add_node(
        Op::Reshape {
            new_shape: vec![hc as i64, d as i64],
        },
        vec![gamma],
        Shape::new(&[hc, d], DType::F32),
    );
    let scaled = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![normed, g2],
        Shape::new(&[m, hc, d], DType::F32),
    );
    let norm_out = g.add_node(
        Op::Reshape {
            new_shape: vec![m as i64, (hc * d) as i64],
        },
        vec![scaled],
        Shape::new(&[m, hc * d], DType::F32),
    );
    let out0_raw = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![norm_out, w0],
        Shape::new(&[m, n0], DType::F32),
    );
    let out0_s = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![out0_raw, inv_hc],
        Shape::new(&[m, n0], DType::F32),
    );
    let out0 = g.add_node(
        Op::Activation(Activation::Silu),
        vec![out0_s],
        Shape::new(&[m, n0], DType::F32),
    );
    let out1 = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![norm_out, w1],
        Shape::new(&[m, n1], DType::F32),
    );
    g.set_outputs(vec![comb, norm_out, out0, out1]);

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    c_cpu.set_param("gamma", &gamma_vals);
    c_cpu.set_param("ones", &ones_vals);
    c_cpu.set_param("zeros", &zeros_vals);
    c_cpu.set_param_typed("w0", &w0_bytes, DType::U8);
    c_cpu.set_param_typed("w1", &w1_bytes, DType::U8);
    let cpu = c_cpu.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)]);

    let run_met = |split_flag: &str, icb_flag: &str| {
        let _sp = rlx_ir::env::scoped("RLX_METAL_HC_MIX_M1_SPLIT", split_flag);
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let mut c_met = Session::new(Device::Metal).compile(g.clone());
        c_met.set_param("gamma", &gamma_vals);
        c_met.set_param("ones", &ones_vals);
        c_met.set_param("zeros", &zeros_vals);
        c_met.set_param_typed("w0", &w0_bytes, DType::U8);
        c_met.set_param_typed("w1", &w1_bytes, DType::U8);
        c_met.run(&[("res", &res_vals), ("y", &y_vals), ("inj_raw", &inj_vals)])
    };
    let fused_ref = run_met("0", "1");
    for icb_flag in ["0", "1"] {
        let split_out = run_met("1", icb_flag);
        for i in 0..cpu.len() {
            let peak = cpu[i].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_cpu = cpu[i]
                .iter()
                .zip(&split_out[i])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_fused = fused_ref[i]
                .iter()
                .zip(&split_out[i])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("wave57 split m=1 icb={icb_flag} out[{i}] peak={peak:.4} vs_cpu={max_cpu:.3e} vs_fused={max_fused:.3e}");
            assert!(
                max_cpu <= 1e-3 * (1.0 + peak),
                "split m=1 icb={icb_flag} out[{i}] vs_cpu={max_cpu} > tol"
            );
            // The legacy fused m=1 kernel stores normalized activations in `half` TG mem (`xn_sh`),
            // so `split` (F32 exact, ~1e-6 vs CPU) differs from `fused` by up to `1e-2 * (1 + peak)`.
            assert!(
                max_fused <= 1e-2 * (1.0 + peak),
                "split m=1 icb={icb_flag} out[{i}] vs_fused={max_fused} > tol"
            );
        }
    }

    // 2. Verify ICB command count == 3 (1 ActivationInPlace + 2 cmds for split m=1)
    let dev = metal_device().expect("Metal device");
    let arena = dev.device.new_buffer(
        256 * 1024,
        rlx_metal::mtl::MTLResourceOptions::StorageModeShared,
    );
    let act = Thunk::ActivationInPlace {
        data: 0,
        len: 256,
        act: Activation::Silu,
        dt: rlx_metal::thunk::HalfFlag::F32,
    };
    let hc_mix = Thunk::Qwen4HcCombineRmsNormMix {
        args: rlx_metal::qwen4_prep::Qwen4HcCombineMixArgs {
            res_off: 1024,
            y_off: 10240,
            inject_off: 12288,
            gamma_off: 12544,
            combine_out_off: 20736,
            norm_out_off: 28928,
            w0_byte_off: 0,
            w1_byte_off: 0,
            out0_off: 37120,
            out1_off: 37376,
            n0: 256,
            n1: 4,
            hc: 4,
            d: 2048,
            inv_hc: 0.25,
            eps: 1e-6,
            silu_scale0: 0.25,
            m: 1,
        },
        w0_q: icb_weight_tag_dummy(),
        w1_q: icb_weight_tag_dummy(),
    };
    {
        let _sp = rlx_ir::env::scoped("RLX_METAL_HC_MIX_M1_SPLIT", "1");
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let segs = icb::compile_segments(&[act.clone(), hc_mix.clone()], &arena, Some(&arena), &dev.device);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].segment.command_count, 3);
    }

    // 3. Verify non-opaque hazard_io for Qwen4HcCollapse, Qwen4HcCombineRmsNormMix (m=1), GatedDeltaNet (seq=1)
    let col_a = Thunk::Qwen4HcCollapse {
        x: 0,
        w_q: icb_weight_tag_dummy(),
        xn: 4096,
        out: 40960,
        m: 1,
        k: 256,
        d: 2048,
        hc: 4,
        scheme_id: 20,
    };
    let gdn_a = Thunk::GatedDeltaNet {
        q: 131072,
        k: 135168,
        v: 139264,
        g: 143360,
        beta: 143616,
        state: 144000,
        dst: 150000,
        batch: 1,
        seq: 1,
        heads: 1,
        state_size: 32,
        f16: false,
        gate_per_channel: false,
        carry_state: true,
        save_checkpoints: false,
    };
    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let _sp = rlx_ir::env::scoped("RLX_METAL_HC_MIX_M1_SPLIT", "1");
    let segs = icb::compile_segments(&[col_a, hc_mix, gdn_a], &arena, Some(&arena), &dev.device);
    assert_eq!(segs.len(), 1, "expected all 3 ops in 1 ICB segment");
}

#[test]
fn wave61a_gdn_batched_fused3_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let f = DType::F32;
    let batch = 8usize;
    let nk = 2usize;
    let nv = 4usize;
    let n = 128usize;
    let key_dim = nk * n;
    let val_dim = nv * n;
    let conv_dim = 2 * key_dim + val_dim;

    let mut g = Graph::new("wave61a_gdn_batched_fused3");
    let x = g.input("x", Shape::new(&[batch, 1, conv_dim], f));
    let conv_st = g.input("conv_state", Shape::new(&[batch, 3, conv_dim], f));
    let alpha = g.input("alpha", Shape::new(&[batch, nv], f));
    let beta_pre = g.input("beta", Shape::new(&[batch, nv], f));
    let pad_mask = g.input("pad_mask", Shape::new(&[1, batch], f));
    let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
    let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
    let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
    let scan_st = g.param("scan_state", Shape::new(&[batch, nv, n, n], f));
    let ones = g.param("l2_ones", Shape::new(&[n], f));
    let zb = g.param("l2_zeros", Shape::new(&[n], f));
    let inv = g.add_node(
        Op::Constant {
            data: (1.0f32 / (n as f32).sqrt()).to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], f),
    );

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

    let matches = rlx_metal::qwen4_prep::pure_ir_match_gdn_lazy_fused3(&g);
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].spec.batch, 8);
    assert_eq!(matches[0].spec.seq, 1);
    assert_eq!(matches[0].spec.write_conv_mode, 1);
    assert!(matches[0].spec.has_pad);

    let x0: Vec<f32> = (0..batch * conv_dim)
        .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let x1: Vec<f32> = (0..batch * conv_dim)
        .map(|i| (((i * 11 + 5) % 43) as f32 - 21.0) * 0.03)
        .collect();
    let cin0: Vec<f32> = (0..batch * 3 * conv_dim)
        .map(|i| (((i * 13 + 1) % 37) as f32 - 18.0) * 0.03)
        .collect();
    let cw_v: Vec<f32> = (0..conv_dim * 4)
        .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let a0: Vec<f32> = (0..batch * nv)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let a1: Vec<f32> = (0..batch * nv)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let b0: Vec<f32> = (0..batch * nv)
        .map(|i| (((i * 19 + 9) % 23) as f32 - 11.0) * 0.06)
        .collect();
    let b1: Vec<f32> = (0..batch * nv)
        .map(|i| (((i * 23 + 4) % 27) as f32 - 13.0) * 0.06)
        .collect();
    let ssm_a_v: Vec<f32> = (0..nv).map(|i| -0.08 * (i as f32 + 1.0)).collect();
    let dt_b_v: Vec<f32> = (0..nv).map(|i| 0.1 * (i as f32 - 1.5)).collect();
    let st_v: Vec<f32> = (0..batch * nv * n * n)
        .map(|i| (((i * 3 + 1) % 53) as f32 - 26.0) * 0.004)
        .collect();
    let ones_v = vec![1.0f32; n];
    let zb_v = vec![0.0f32; n];
    let pad_v = vec![1.0f32, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];

    macro_rules! bind_params {
        ($c:expr) => {
            $c.set_param("conv_w", &cw_v);
            $c.set_param("ssm_a", &ssm_a_v);
            $c.set_param("dt_bias", &dt_b_v);
            $c.set_param("scan_state", &st_v);
            $c.set_param("l2_ones", &ones_v);
            $c.set_param("l2_zeros", &zb_v);
        };
    }

    let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
    bind_params!(c_cpu);
    let cpu0 = c_cpu.run(&[
        ("x", &x0),
        ("conv_state", &cin0),
        ("alpha", &a0),
        ("beta", &b0),
        ("pad_mask", &pad_v),
    ]);
    let cpu1 = c_cpu.run(&[
        ("x", &x1),
        ("conv_state", &cpu0[1]),
        ("alpha", &a1),
        ("beta", &b1),
        ("pad_mask", &pad_v),
    ]);

    for icb_flag in ["0", "1"] {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        for tiles in ["1", "2", "4"] {
            let _tiles = rlx_ir::env::scoped("RLX_METAL_GDN_FUSED3_TILES", tiles);
            let mut c_met = Session::new(Device::Metal).compile(g.clone());
            bind_params!(c_met);
            let met0 = c_met.run(&[
                ("x", &x0),
                ("conv_state", &cin0),
                ("alpha", &a0),
                ("beta", &b0),
                ("pad_mask", &pad_v),
            ]);
            let met1 = c_met.run(&[
                ("x", &x1),
                ("conv_state", &met0[1]),
                ("alpha", &a1),
                ("beta", &b1),
                ("pad_mask", &pad_v),
            ]);
            for (step, (cpu, met)) in [(0usize, (&cpu0, &met0)), (1usize, (&cpu1, &met1))] {
                let y_err = cpu[0]
                    .iter()
                    .zip(&met[0])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let c_err = cpu[1]
                    .iter()
                    .zip(&met[1])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    y_err < 1e-4,
                    "batched_fused3 y mismatch icb={icb_flag} tiles={tiles} step={step}: max_abs={y_err:.3e}"
                );
                assert!(
                    c_err < 1e-4,
                    "batched_fused3 next_conv mismatch icb={icb_flag} tiles={tiles} step={step}: max_abs={c_err:.3e}"
                );
            }
        }
    }
}

#[test]
fn wave61b_gdn_lazy_ring_batched_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
    let f = DType::F32;
    let batch = 4usize;
    let seq = 4usize;
    let nk = 2usize;
    let nv = 6usize;
    let n = 128usize;
    let key_dim = nk * n;
    let val_dim = nv * n;
    let conv_dim = 2 * key_dim + val_dim;
    let conv_ring_slots = 16usize;
    let ring_slots = 24usize;
    let ring_stride = 2 * nv * n + nv;

    let build_graph = |b: usize| -> Graph {
        let mut g = Graph::new(if b == 1 {
            "wave61b_gdn_lazy_ring_ref1"
        } else {
            "wave61b_gdn_lazy_ring_batched"
        });
        let x = g.input("x", Shape::new(&[b, seq, conv_dim], f));
        let alpha = g.input("alpha", Shape::new(&[b * seq, nv], f));
        let beta_pre = g.input("beta", Shape::new(&[b * seq, nv], f));
        let pad_mask = g.input("pad_mask", Shape::new(&[b, seq], f));
        let ctrl = g.input("gdn_ring_ctrl", Shape::new(&[b * 5], f));

        let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
        let conv_ring = g.param("conv_ring", Shape::new(&[b, conv_ring_slots, conv_dim], f));
        let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
        let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
        let scan_st = g.param("scan_state", Shape::new(&[b, nv, n, n], f));
        let gdn_ring = g.param("gdn_ring", Shape::new(&[b, ring_slots, ring_stride], f));
        let ones = g.param("l2_ones", Shape::new(&[n], f));
        let zb = g.param("l2_zeros", Shape::new(&[n], f));
        let inv = g.add_node(
            Op::Constant {
                data: (1.0f32 / (n as f32).sqrt()).to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], f),
        );

        let keep = g.add_node(
            Op::Reshape {
                new_shape: vec![(b * seq) as i64, 1],
            },
            vec![pad_mask],
            Shape::new(&[b * seq, 1], f),
        );
        let biased = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![alpha, dt_bias],
            Shape::new(&[b * seq, nv], f),
        );
        let sp = g.add_node(
            Op::Activation(Activation::Softplus),
            vec![biased],
            Shape::new(&[b * seq, nv], f),
        );
        let g_raw = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![ssm_a, sp],
            Shape::new(&[b * seq, nv], f),
        );
        let g_masked = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![g_raw, keep],
            Shape::new(&[b * seq, nv], f),
        );
        let gate_g = g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nv as i64],
            },
            vec![g_masked],
            Shape::new(&[b, seq, nv], f),
        );
        let sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![beta_pre],
            Shape::new(&[b * seq, nv], f),
        );
        let b_masked = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![sig, keep],
            Shape::new(&[b * seq, nv], f),
        );
        let beta = g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nv as i64],
            },
            vec![b_masked],
            Shape::new(&[b, seq, nv], f),
        );

        let mut conv_attrs = Vec::with_capacity(24);
        for v in [seq, conv_dim, 4usize, 1usize, 0usize, conv_ring_slots] {
            conv_attrs.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let conv_raw = g.add_node(
            Op::Custom {
                name: rlx_metal::qwen4_prep::OP_QWEN4_CARRIED_CONV1D_RING.to_string(),
                num_inputs: 4,
                attrs: conv_attrs,
            },
            vec![x, conv_ring, conv_w, ctrl],
            Shape::new(&[b, seq, conv_dim], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![conv_raw],
            Shape::new(&[b, seq, conv_dim], f),
        );
        let q_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 0,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[b, seq, key_dim], f),
        );
        let k_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: key_dim,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[b, seq, key_dim], f),
        );
        let v_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 2 * key_dim,
                len: val_dim,
            },
            vec![silu],
            Shape::new(&[b, seq, val_dim], f),
        );
        let q4 = g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nk as i64, n as i64],
            },
            vec![q_part],
            Shape::new(&[b, seq, nk, n], f),
        );
        let k4 = g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nk as i64, n as i64],
            },
            vec![k_part],
            Shape::new(&[b, seq, nk, n], f),
        );
        let v4 = g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nv as i64, n as i64],
            },
            vec![v_part],
            Shape::new(&[b, seq, nv, n], f),
        );
        let q_n = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![q4, ones, zb],
            Shape::new(&[b, seq, nk, n], f),
        );
        let k_n = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![k4, ones, zb],
            Shape::new(&[b, seq, nk, n], f),
        );
        let q_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![q_n, inv],
            Shape::new(&[b, seq, nk, n], f),
        );
        let k_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![k_n, inv],
            Shape::new(&[b, seq, nk, n], f),
        );
        // nv = 6, nk = 2 -> tile factor 3
        let q_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![q_l2, q_l2, q_l2],
            Shape::new(&[b, seq, nv, n], f),
        );
        let k_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![k_l2, k_l2, k_l2],
            Shape::new(&[b, seq, nv, n], f),
        );
        let mut gdn_attrs = Vec::with_capacity(12);
        for v in [n, conv_ring_slots, ring_slots] {
            gdn_attrs.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let y = g.add_node(
            Op::Custom {
                name: rlx_metal::qwen4_prep::OP_QWEN4_GDN_LAZY.to_string(),
                num_inputs: 8,
                attrs: gdn_attrs,
            },
            vec![q_rep, k_rep, v4, gate_g, beta, scan_st, gdn_ring, ctrl],
            Shape::new(&[b, seq, nv, n], f),
        );
        g.set_outputs(vec![y]);
        g
    };

    let g_ref = build_graph(1);
    let g_bat = build_graph(batch);
    let m_bat = rlx_metal::qwen4_prep::pure_ir_match_gdn_lazy_ring_fused3(&g_bat);
    assert_eq!(m_bat.len(), 1, "expected 1 batched lazy-ring fused3 match");
    assert_eq!(m_bat[0].spec.batch, batch);
    assert_eq!(m_bat[0].spec.seq, seq);
    assert!(m_bat[0].spec.has_pad);

    let cw_v: Vec<f32> = (0..conv_dim * 4)
        .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let ssm_a_v: Vec<f32> = (0..nv).map(|i| -0.07 * (i as f32 + 1.0)).collect();
    let dt_b_v: Vec<f32> = (0..nv).map(|i| 0.09 * (i as f32 - 2.0)).collect();
    let ones_v = vec![1.0f32; n];
    let zb_v = vec![0.0f32; n];

    let conv_slot = conv_ring_slots * conv_dim;
    let ring_slot = ring_slots * ring_stride;
    let scan_slot = nv * n * n;

    let conv_init: Vec<f32> = (0..batch * conv_slot)
        .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.025)
        .collect();
    let scan_init: Vec<f32> = (0..batch * scan_slot)
        .map(|i| (((i * 3 + 1) % 53) as f32 - 26.0) * 0.004)
        .collect();
    let ring_init = vec![0.0f32; batch * ring_slot];

    // 3 rounds with staggered per-slot accepted lengths, rollback, flush, and 1 idle slot (slot 2).
    let round_ctrls: [[ [f32; 5]; 4 ]; 3] = [
        // round 0: replay=0, staggered conv_write, slot 3 flushes immediately
        [
            [0.0, 0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 2.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 0.0, 4.0], // idle slot (pad all 0)
            [0.0, 0.0, 1.0, 1.0, 7.0],
        ],
        // round 1: partial accept & rollback ([1, 3, 0, 2]), slot 1 flushes
        [
            [0.0, 1.0, 1.0, 0.0, 4.0],
            [2.0, 3.0, 5.0, 1.0, 8.0],
            [0.0, 0.0, 0.0, 0.0, 4.0],
            [1.0, 2.0, 3.0, 0.0, 9.0],
        ],
        // round 2: wraparound write + flush on slot 0
        [
            [0.0, 3.0, 3.0, 1.0, 6.0],
            [5.0, 2.0, 7.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 0.0, 4.0],
            [1.0, 4.0, 5.0, 1.0, 11.0],
        ],
    ];
    let round_pads: [[ [f32; 4]; 4 ]; 3] = [
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
    ];
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|r| {
            (0..batch * seq * conv_dim)
                .map(|i| (((i * (7 + r * 2) + 3 + r) % 41) as f32 - 20.0) * 0.03)
                .collect()
        })
        .collect();
    let alphas: Vec<Vec<f32>> = (0..3)
        .map(|r| {
            (0..batch * seq * nv)
                .map(|i| (((i * (13 + r) + 5) % 31) as f32 - 15.0) * 0.05)
                .collect()
        })
        .collect();
    let betas: Vec<Vec<f32>> = (0..3)
        .map(|r| {
            (0..batch * seq * nv)
                .map(|i| (((i * (17 + r) + 9) % 23) as f32 - 11.0) * 0.06)
                .collect()
        })
        .collect();

    // Run 4 independent batch=1 Metal reference graphs (ICB=0).
    let mut ref_ys = vec![vec![0.0f32; batch * seq * nv * n]; 3];
    let mut ref_convs = vec![0.0f32; batch * conv_slot];
    let mut ref_rings = vec![0.0f32; batch * ring_slot];
    let mut ref_scans = vec![0.0f32; batch * scan_slot];
    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "0");
        for b in 0..batch {
            let mut c = Session::new(Device::Metal).compile(g_ref.clone());
            c.set_param("conv_w", &cw_v);
            c.set_param("ssm_a", &ssm_a_v);
            c.set_param("dt_bias", &dt_b_v);
            c.set_param("l2_ones", &ones_v);
            c.set_param("l2_zeros", &zb_v);
            c.set_param("conv_ring", &conv_init[b * conv_slot..(b + 1) * conv_slot]);
            c.set_param("scan_state", &scan_init[b * scan_slot..(b + 1) * scan_slot]);
            c.set_param("gdn_ring", &ring_init[b * ring_slot..(b + 1) * ring_slot]);
            for r in 0..3 {
                let x_b = &xs[r][b * seq * conv_dim..(b + 1) * seq * conv_dim];
                let a_b = &alphas[r][b * seq * nv..(b + 1) * seq * nv];
                let bt_b = &betas[r][b * seq * nv..(b + 1) * seq * nv];
                let p_b = &round_pads[r][b];
                let ct_b = &round_ctrls[r][b];
                let outs = c.run(&[
                    ("x", x_b),
                    ("alpha", a_b),
                    ("beta", bt_b),
                    ("pad_mask", p_b),
                    ("gdn_ring_ctrl", ct_b),
                ]);
                let y_slot = seq * nv * n;
                ref_ys[r][b * y_slot..(b + 1) * y_slot].copy_from_slice(&outs[0]);
            }
            ref_convs[b * conv_slot..(b + 1) * conv_slot]
                .copy_from_slice(&c.read_gpu_handle("conv_ring").expect("conv_ring"));
            ref_rings[b * ring_slot..(b + 1) * ring_slot]
                .copy_from_slice(&c.read_gpu_handle("gdn_ring").expect("gdn_ring"));
            ref_scans[b * scan_slot..(b + 1) * scan_slot]
                .copy_from_slice(&c.read_gpu_handle("scan_state").expect("scan_state"));
        }
    }

    for (mode_name, icb_mode, use_icb) in [
        ("direct", "off", Some("0")),
        ("icb_on", "on", None),
    ] {
        let _m = rlx_ir::env::scoped("RLX_METAL_ICB_MODE", icb_mode);
        let _u = use_icb.map(|v| rlx_ir::env::scoped("RLX_USE_ICB", v));
        let mut c = Session::new(Device::Metal).compile(g_bat.clone());
        c.set_param("conv_w", &cw_v);
        c.set_param("ssm_a", &ssm_a_v);
        c.set_param("dt_bias", &dt_b_v);
        c.set_param("l2_ones", &ones_v);
        c.set_param("l2_zeros", &zb_v);
        c.set_param("conv_ring", &conv_init);
        c.set_param("scan_state", &scan_init);
        c.set_param("gdn_ring", &ring_init);
        for r in 0..3 {
            let pads_flat: Vec<f32> = round_pads[r].iter().flat_map(|p| p.iter().copied()).collect();
            let ctrl_flat: Vec<f32> = round_ctrls[r].iter().flat_map(|ct| ct.iter().copied()).collect();
            let outs = c.run(&[
                ("x", &xs[r]),
                ("alpha", &alphas[r]),
                ("beta", &betas[r]),
                ("pad_mask", &pads_flat),
                ("gdn_ring_ctrl", &ctrl_flat),
            ]);
            let y_err = ref_ys[r]
                .iter()
                .zip(&outs[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                y_err < 1e-4,
                "wave61b lazy_ring batched y mismatch mode={mode_name} round={r}: max_abs={y_err:.3e}"
            );
        }
        let got_conv = c.read_gpu_handle("conv_ring").expect("conv_ring");
        let got_ring = c.read_gpu_handle("gdn_ring").expect("gdn_ring");
        let got_scan = c.read_gpu_handle("scan_state").expect("scan_state");
        for (label, got, want) in [
            ("conv_ring", &got_conv, &ref_convs),
            ("gdn_ring", &got_ring, &ref_rings),
            ("scan_state", &got_scan, &ref_scans),
        ] {
            let err = want
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < 1e-4,
                "wave61b lazy_ring batched {label} mismatch mode={mode_name}: max_abs={err:.3e}"
            );
        }
    }
}
