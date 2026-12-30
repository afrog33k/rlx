// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Packed GGUF `Op::DequantMatMul` PREFILL parity (m > 1) — Metal vs CPU.
//!
//! Decode (m == 1) uses the fused `q4k_mv_f32*` GEMV kernels. Prefill
//! (seq > 1 → m > 1) takes the thunk `else` branch: the `dequant_gguf` MSL
//! kernel expands the packed Q4_K / Q6_K weight `[n, k]` to an f32 scratch,
//! then `encode_mps_sgemm_bt` runs a real `MPSMatrixMultiplication` sgemm
//! (B^T). This is NOT the MPSGraph path (which never sees packed GGUF — see
//! `can_lower_dequant_in_mps`). These cases prove the m > 1 GEMM matches the
//! CPU `DequantMatMul` reference over the same packed bytes.

#![cfg(target_os = "macos")]

use rlx_ir::op::{Activation, BinaryOp, MaskKind};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

/// Build `[m, n] = x[m, k] @ dequant(w)[n, k]^T` for a packed GGUF weight and
/// compare Metal against the CPU reference over identical packed bytes.
/// Returns the max abs elementwise difference.
fn run_case(
    scheme: QuantScheme,
    ggml: rlx_gguf::GgmlType,
    m: usize,
    k: usize,
    n: usize,
) -> Option<f32> {
    run_case_scale(scheme, ggml, m, k, n).map(|(d, _)| d)
}

/// [`run_case`] with the CPU result's own peak, so a relative bound can be
/// applied where the arithmetic is a half-precision staging (the F16 twins).
fn run_case_scale(
    scheme: QuantScheme,
    ggml: rlx_gguf::GgmlType,
    m: usize,
    k: usize,
    n: usize,
) -> Option<(f32, f32)> {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return None;
    }

    // Weight is row-major [n, k]: output column c owns k contiguous values.
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();

    let mut g = Graph::new("gguf_dq_prefill");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);

    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        c.set_param_typed("w", &packed, DType::U8);
        c.run(&[("x", x.as_slice())]).remove(0)
    };

    let metal = run(Device::Metal);
    let cpu = run(Device::Cpu);
    assert_eq!(metal.len(), m * n, "metal output len");
    assert_eq!(cpu.len(), m * n, "cpu output len");
    let max_abs = cpu
        .iter()
        .zip(&metal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cmax = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mmax = metal.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!(
        "gguf_dequant_matmul {scheme:?} m={m} k={k} n={n}: max_abs={max_abs:.6e} cpu_max={cmax:.4} metal_max={mmax:.4}"
    );
    Some((max_abs, cmax))
}

/// All cases run inside ONE `#[test]` so they execute serially on a single
/// thread. The m > 1 prefill path uses `MPSMatrixMultiplication`, whose global
/// matrix/kernel cache is not safe to build concurrently from the independent
/// `Session`s that parallel test threads create — splitting into separate
/// `#[test]` fns SIGSEGVs under the default multi-thread harness.
/// A CHAIN of DequantMatMuls interspersed with activations — forces many
/// MPSGraph/thunk segment boundaries (`mps_graph_hybrid` splits at every
/// DequantMatMul), the way the 64-layer 27B does. A single DequantMatMul is
/// bit-exact; this checks the metal segmentation/boundary-I/O across many.
#[test]
fn gguf_dequant_matmul_chain_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let m = 4usize;
    let k = 256usize; // square weights so we can chain
    let n_layers = 8usize;
    let scheme = QuantScheme::GgufQ1_0;

    let mut g = Graph::new("gguf_dq_chain");
    let mut cur = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut packs: Vec<(String, Vec<u8>)> = Vec::new();
    for l in 0..n_layers {
        let w_row: Vec<f32> = (0..k * k)
            .map(|i| ((i as f32 + l as f32 * 7.0) * 0.011).sin() * 0.3)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q1_0).expect("q");
        let name = format!("w{l}");
        let w = g.param(&name, Shape::new(&[packed.len()], DType::U8));
        let mm = g.add_node(
            Op::DequantMatMul { scheme },
            vec![cur, w],
            Shape::new(&[m, k], DType::F32),
        );
        // activation between layers → forces a segment boundary + keeps
        // values bounded (silu).
        cur = g.add_node(
            Op::Activation(Activation::Silu),
            vec![mm],
            Shape::new(&[m, k], DType::F32),
        );
        packs.push((name, packed));
    }
    g.set_outputs(vec![cur]);

    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        for (name, packed) in &packs {
            c.set_param_typed(name, packed, DType::U8);
        }
        c.run(&[("x", x.as_slice())]).remove(0)
    };
    let metal = run(Device::Metal);
    let cpu = run(Device::Cpu);
    let max_abs = cpu
        .iter()
        .zip(&metal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f32 = cpu.iter().zip(&metal).map(|(a, b)| a * b).sum();
    let nc: f32 = cpu.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nm: f32 = metal.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (nc * nm + 1e-9);
    eprintln!("gguf_dequant_matmul CHAIN({n_layers}L) Q1_0: max_abs={max_abs:.6e} cos={cos:.6}");
    assert!(
        cos > 0.999,
        "dequant-matmul chain metal diverges: cos={cos} max_abs={max_abs}"
    );
}

/// Isolates the Bonsai-27B **padded-prefill hybrid** divergence: a leading
/// `RmsNorm` (MPSGraph-lowered) feeding a Q1_0 `DequantMatMul` chain (thunk
/// boundaries) at a LARGE `m` (padded seq, e.g. 96). The 27B degenerated
/// (cos≈-0.14) only at max_seq≈96 through `run_via_mps_hybrid`; the m=4 chain
/// test above is bit-exact, so the trigger is the large-m boundary hand-off
/// between an MPSGraph sub-graph output and the next thunk's input.
/// `RLX_HYBRID_M` overrides m (default 96); set 4 to see it pass.
#[test]
fn hybrid_rmsnorm_dequant_large_m_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let m: usize = rlx_ir::env::var("RLX_HYBRID_M")
        .and_then(|s| s.parse().ok())
        .unwrap_or(96);
    let k: usize = rlx_ir::env::var("RLX_HYBRID_K")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256); // square so we can chain
    let n_layers = 4usize;
    let scheme = QuantScheme::GgufQ1_0;

    let mut g = Graph::new("hybrid_rmsnorm_dq");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[k], DType::F32));
    let beta = g.param("beta", Shape::new(&[k], DType::F32));
    // RmsNorm → MPSGraph segment; its output feeds the first dequant thunk.
    let mut cur = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-6,
        },
        vec![x_in, gamma, beta],
        Shape::new(&[m, k], DType::F32),
    );
    let mut packs: Vec<(String, Vec<u8>)> = Vec::new();
    for l in 0..n_layers {
        let w_row: Vec<f32> = (0..k * k)
            .map(|i| ((i as f32 + l as f32 * 7.0) * 0.011).sin() * 0.3)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q1_0).expect("q");
        let name = format!("w{l}");
        let w = g.param(&name, Shape::new(&[packed.len()], DType::U8));
        let mm = g.add_node(
            Op::DequantMatMul { scheme },
            vec![cur, w],
            Shape::new(&[m, k], DType::F32),
        );
        // RmsNorm between layers → another MPSGraph segment boundary, plus
        // keeps values bounded (mirrors qwen35's pre-attn / pre-ffn norms).
        cur = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![mm, gamma, beta],
            Shape::new(&[m, k], DType::F32),
        );
        packs.push((name, packed));
    }
    g.set_outputs(vec![cur]);

    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let gamma_v = vec![1.0f32; k];
    let beta_v = vec![0.0f32; k];
    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        c.set_param("gamma", &gamma_v);
        c.set_param("beta", &beta_v);
        for (name, packed) in &packs {
            c.set_param_typed(name, packed, DType::U8);
        }
        c.run(&[("x", x.as_slice())]).remove(0)
    };
    let metal = run(Device::Metal);
    let cpu = run(Device::Cpu);
    let max_abs = cpu
        .iter()
        .zip(&metal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f32 = cpu.iter().zip(&metal).map(|(a, b)| a * b).sum();
    let nc: f32 = cpu.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nm: f32 = metal.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (nc * nm + 1e-9);
    eprintln!(
        "hybrid RmsNorm+Q1_0 chain m={m} k={k} {n_layers}L: max_abs={max_abs:.6e} cos={cos:.6}"
    );
    assert!(
        cos > 0.999,
        "hybrid rmsnorm+dequant m={m} metal diverges: cos={cos} max_abs={max_abs}"
    );
}

/// Fused `q1_0_mm_f32` parity: SEVERAL large-n Q1_0 `DequantMatMul`s in ONE
/// graph (all reading the same `x`), the way each Bonsai-27B layer fires
/// qkv/gate/ffn projections. Exercises the packed-weight-direct GEMM at
/// Bonsai's k=5120/n=6144 scale and asserts non-zero, NaN-free output matching
/// CPU. (NB: the shared-scratch race that zeroed these projections on the old
/// `dequant_gguf → scratch → MPS sgemm` path only reproduces at full 64-layer
/// graph scale — see the e2e Bonsai run — so this guards the fused path's
/// correctness rather than reproducing the race itself.)
#[test]
fn gguf_dequant_matmul_multi_large_n_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let m = 8usize;
    let k = 5120usize; // Bonsai hidden
    let n = 6144usize; // Bonsai GDN inner (large n that raced to zero)
    let n_proj = 4usize;
    let scheme = QuantScheme::GgufQ1_0;

    let mut g = Graph::new("gguf_dq_multi_large");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut packs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut outs = Vec::new();
    for p in 0..n_proj {
        let w_row: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32 + p as f32 * 3.0) * 0.011).sin() * 0.4)
            .collect();
        let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q1_0).expect("q");
        let name = format!("w{p}");
        let w = g.param(&name, Shape::new(&[packed.len()], DType::U8));
        let mm = g.add_node(
            Op::DequantMatMul { scheme },
            vec![x_in, w],
            Shape::new(&[m, n], DType::F32),
        );
        outs.push(mm);
        packs.push((name, packed));
    }
    g.set_outputs(outs);

    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let run = |device: Device| -> Vec<Vec<f32>> {
        let mut c = Session::new(device).compile(g.clone());
        for (name, packed) in &packs {
            c.set_param_typed(name, packed, DType::U8);
        }
        c.run(&[("x", x.as_slice())])
    };
    let metal = run(Device::Metal);
    let cpu = run(Device::Cpu);
    for p in 0..n_proj {
        let mmax = metal[p].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let nan = metal[p].iter().filter(|v| v.is_nan()).count();
        let max_abs = cpu[p]
            .iter()
            .zip(&metal[p])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("proj {p}: metal_max={mmax:.4} nan={nan} max_abs_vs_cpu={max_abs:.4}");
        assert!(
            mmax > 0.0 && nan == 0,
            "proj {p} Metal produced zeros/NaN (scratch race)"
        );
        assert!(max_abs < 2.0, "proj {p} Metal vs CPU max_abs={max_abs}");
    }
}

#[test]
fn gguf_dequant_matmul_prefill_matches_cpu() {
    // (scheme, ggml, m, k, n, tol, label)
    let cases: &[(
        QuantScheme,
        rlx_gguf::GgmlType,
        usize,
        usize,
        usize,
        f32,
        &str,
    )] = &[
        // Task-specified prefill shape: m=4, one Q4_K superblock (k=256), n=8.
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            4,
            256,
            8,
            1e-3,
            "Q4_K prefill",
        ),
        (
            QuantScheme::GgufQ6K,
            rlx_gguf::GgmlType::Q6K,
            4,
            256,
            8,
            1e-3,
            "Q6_K prefill",
        ),
        // k=512 (two superblocks), wider n, larger m → real GEMM tiling.
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            7,
            512,
            16,
            1e-3,
            "Q4_K multi-superblock",
        ),
        (
            QuantScheme::GgufQ6K,
            rlx_gguf::GgmlType::Q6K,
            7,
            512,
            16,
            1e-3,
            "Q6_K multi-superblock",
        ),
        // Decode (m=1) regression guard: fused GEMV path must stay correct.
        (
            QuantScheme::GgufQ4K,
            rlx_gguf::GgmlType::Q4K,
            1,
            256,
            8,
            1e-3,
            "Q4_K decode",
        ),
        // Q1_0 (prism-ml Bonsai-27B) — 128-elem blocks, on-device dequant.
        (
            QuantScheme::GgufQ1_0,
            rlx_gguf::GgmlType::Q1_0,
            4,
            256,
            8,
            1e-2,
            "Q1_0 prefill",
        ),
        (
            QuantScheme::GgufQ1_0,
            rlx_gguf::GgmlType::Q1_0,
            7,
            512,
            16,
            2e-2,
            "Q1_0 multi-block",
        ),
        // Bonsai FFN scale: k=5120 (hidden), n=6144 (ffn). Directly the
        // 27B-on-Metal DequantMatMul the synth F32 path can't exercise.
        (
            QuantScheme::GgufQ1_0,
            rlx_gguf::GgmlType::Q1_0,
            8,
            5120,
            6144,
            2.0,
            "Q1_0 bonsai-ffn-scale",
        ),
        // PADDED-PREFILL scale: m=96 (the max_seq bucket that degenerated the
        // real 27B), k=5120, n=10240 (GDN qkv projection). The dump showed
        // this exact node emit ALL zeros (nz=0/983040) on Metal at m=96 while
        // m=8/32 are correct — isolates encode_mps_sgemm_bt at large m·n.
        (
            QuantScheme::GgufQ1_0,
            rlx_gguf::GgmlType::Q1_0,
            96,
            5120,
            10240,
            3.0,
            "Q1_0 bonsai m96 n10240",
        ),
        (
            QuantScheme::GgufQ1_0,
            rlx_gguf::GgmlType::Q1_0,
            96,
            5120,
            6144,
            3.0,
            "Q1_0 bonsai m96 n6144",
        ),
        // Small-M Q8_0 (a verify pass): k=96 is a 32-element multiple but NOT a
        // multiple of 256, so neither the staged `q8_0_mm_f32_xs` (k%256) nor
        // the simdgroup GEMM (m >= 48) can serve it — and `gguf_fused_gemm_
        // taken` reserves it no dequant scratch. Only `q8_0_mm_f32_sg_tm4/tm8`
        // can, so these values matching the CPU reference also prove the new
        // gate is the one that ran.
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 2, 96, 8, 2e-3, "Q8_0 tm4 m2"),
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 3, 96, 13, 2e-3, "Q8_0 tm4 m3"),
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 4, 96, 8, 2e-3, "Q8_0 tm4 m4"),
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 5, 96, 5, 2e-3, "Q8_0 tm8 m5"),
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 8, 96, 8, 2e-3, "Q8_0 tm8 m8"),
        // Dense simdgroup GEMMs (WS-3, Pass-1). `m = 64` is the q8_0 tile with
        // a whole row band; `n = 72` leaves a partial column band. Above 8
        // rows NVFP4 had no GPU GEMM at all (it dequantized to f32 for MPS),
        // so `m = 16` with `k = 128` (two 64-value blocks) and `n = 72` is the
        // shape that proves `nvfp4_mm_f32_sg` both runs and matches.
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, 64, 256, 72, 2e-3, "Q8_0 sg m64"),
        (
            QuantScheme::GgufNVFP4,
            rlx_gguf::GgmlType::NVFP4,
            16,
            128,
            72,
            3e-3,
            "NVFP4 sg m16",
        ),
        (
            QuantScheme::GgufNVFP4,
            rlx_gguf::GgmlType::NVFP4,
            65,
            256,
            64,
            3e-3,
            "NVFP4 sg m65",
        ),
    ];
    for &(scheme, ggml, m, k, n, tol, label) in cases {
        if let Some(max_abs) = run_case(scheme, ggml, m, k, n) {
            assert!(
                max_abs < tol,
                "{label} Metal vs CPU max_abs={max_abs} (tol {tol})"
            );
        }
    }
    // P1-2: the F16 tensor-core twins (`RLX_METAL_F16_MMA=1`) on the same
    // shapes. Thread-scoped, so no other test in this binary sees the switch.
    // Half staging is a rounding the f32 path does not do, so the pin is 2e-3.
    {
        let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
        for &(scheme, ggml, m, k, n, _tol, label) in cases {
            let dense_sg = matches!(scheme, QuantScheme::GgufQ8_0 | QuantScheme::GgufNVFP4);
            let takes_f16 = match scheme {
                QuantScheme::GgufQ8_0 => m > 8,
                QuantScheme::GgufNVFP4 => m > 8,
                _ => false,
            };
            if !(dense_sg && takes_f16) {
                continue;
            }
            if let Some((max_abs, cpu_max)) = run_case_scale(scheme, ggml, m, k, n) {
                let tol = 2e-3 * (1.0 + cpu_max);
                assert!(
                    max_abs < tol,
                    "F16 {label} Metal vs CPU max_abs={max_abs} (tol {tol}, cpu_max {cpu_max})"
                );
            }
        }
    }
}

#[test]
fn q1_0_decode_amp_f16_gemv_only_matches_f32() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let m = 1usize;
    let k = 256usize;
    let n = 64usize;
    let scheme = QuantScheme::GgufQ1_0;
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q1_0).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();

    let mut g = Graph::new("q1_amp_gemv");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);

    let feeds = [("x", x.as_slice())];
    let run = |device: Device, amp: bool| -> Vec<f32> {
        let mut opts = rlx_runtime::CompileOptions::new();
        if amp {
            opts = opts.policy(rlx_runtime::PrecisionPolicy::AutoMixed);
        }
        let mut c = Session::new(device).compile_with(g.clone(), &opts);
        c.set_param_typed("w", &packed, DType::U8);
        c.run(&feeds).remove(0)
    };

    let cpu = run(Device::Cpu, false);
    let metal_f32 = run(Device::Metal, false);
    let metal_amp = run(Device::Metal, true);
    let cos = |a: &[f32], b: &[f32]| {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        dot / (na * nb + 1e-9)
    };
    let c_amp = cos(&cpu, &metal_amp);
    let c_pair = cos(&metal_f32, &metal_amp);
    eprintln!("q1_0 AMP f16 GEMV-only: cos(cpu,amp)={c_amp:.6} cos(f32,amp)={c_pair:.6}");
    assert!(
        c_amp > 0.99,
        "Metal AMP Q1 GEMV diverges vs CPU: cos={c_amp}"
    );
    assert!(
        c_pair > 0.99,
        "Metal AMP vs F32 Q1 GEMV diverges: cos={c_pair}"
    );
}

/// True f16 residual stream under AMP: decode Q1_0 GEMV + residual add.
/// Compares Metal AlwaysF32 vs Metal AutoMixed (f16 acts / residual) and
/// both against CPU F32. Exercises `x_f16` / `dst_f16` / `res_f16` on the
/// simdgroup Q1 kernels (weight-BW path: packed W + half activation traffic).
#[test]
fn q1_0_decode_amp_f16_residual_matches_f32() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let m = 1usize;
    let k = 256usize;
    let n = 64usize; // %8==0 → SG path
    let scheme = QuantScheme::GgufQ1_0;

    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::Q1_0).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let res: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).cos() * 0.25).collect();

    let mut g = Graph::new("q1_amp_residual");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let res_in = g.input("res", Shape::new(&[m, n], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let mm = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    let y = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![res_in, mm],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);

    let feeds = [("x", x.as_slice()), ("res", res.as_slice())];
    let run = |device: Device, amp: bool| -> Vec<f32> {
        let mut opts = rlx_runtime::CompileOptions::new();
        if amp {
            opts = opts.policy(rlx_runtime::PrecisionPolicy::AutoMixed);
        }
        let mut c = Session::new(device).compile_with(g.clone(), &opts);
        c.set_param_typed("w", &packed, DType::U8);
        c.run(&feeds).remove(0)
    };

    let cpu = run(Device::Cpu, false);
    let metal_f32 = run(Device::Metal, false);
    let metal_amp = run(Device::Metal, true);

    let cos = |a: &[f32], b: &[f32]| {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        dot / (na * nb + 1e-9)
    };
    let max_abs = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let c_f32 = cos(&cpu, &metal_f32);
    let c_amp = cos(&cpu, &metal_amp);
    let c_pair = cos(&metal_f32, &metal_amp);
    eprintln!(
        "q1_0 AMP f16 residual: cos(cpu,metal_f32)={c_f32:.6} cos(cpu,amp)={c_amp:.6} \
         cos(f32,amp)={c_pair:.6} max_abs(f32,amp)={:.4e}",
        max_abs(&metal_f32, &metal_amp)
    );
    assert!(c_f32 > 0.999, "Metal F32 Q1 residual diverges: cos={c_f32}");
    assert!(
        c_amp > 0.99,
        "Metal AMP Q1 residual diverges vs CPU: cos={c_amp}"
    );
    assert!(
        c_pair > 0.99,
        "Metal AMP vs F32 residual stream diverges: cos={c_pair}"
    );
}

#[test]
fn q2_0_decode_gemv_matches_reference() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let k = 256usize;
    let n = 16usize;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut packed = Vec::with_capacity(n * (k / 128) * 34);
    let mut reference = vec![0.0f32; n];
    for row in 0..n {
        for block in 0..(k / 128) {
            let d = 0.125 + (row * 2 + block) as f32 * 0.003;
            let d_half = half::f16::from_f32(d);
            let d_ref = d_half.to_f32();
            packed.extend_from_slice(&d_half.to_le_bytes());
            for byte in 0..32usize {
                let mut bits = 0u8;
                for lane in 0..4usize {
                    let code = ((row + block + byte + lane) & 3) as u8;
                    bits |= code << (lane * 2);
                    let j = block * 128 + byte * 4 + lane;
                    reference[row] += x[j] * (code as f32 - 1.0) * d_ref;
                }
                packed.push(bits);
            }
        }
    }
    let mut g = Graph::new("q2_0_decode_gemv");
    let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ2_0,
        },
        vec![x_in, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Metal).compile(g);
    c.set_param_typed("w", &packed, DType::U8);
    let metal = c.run(&[("x", x.as_slice())]).remove(0);
    let max_abs = reference
        .iter()
        .zip(&metal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs < 2e-3, "Q2_0 decode Metal max_abs={max_abs}");
}

/// G8_0 (Doses AI Pestle `token_embd` / lm_head): four bf16 scales per
/// 32-element block, one per group of 8. Exercises the finer scale
/// granularity — a block-wide scale would fail this by construction,
/// since group 3 is 64× group 0.
#[test]
fn g8_0_decode_gemv_matches_reference() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    use rlx_gguf::g8_dequant::{G8_0_BLOCK_BYTES, QKG8_0};
    let k = 128usize;
    let n = 16usize;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let nblocks = k / QKG8_0;
    let mut packed = Vec::with_capacity(n * nblocks * G8_0_BLOCK_BYTES);
    let mut reference = vec![0.0f32; n];
    for row in 0..n {
        for block in 0..nblocks {
            let mut d_ref = [0.0f32; 4];
            for (g, slot) in d_ref.iter_mut().enumerate() {
                // Spread scales widely across the four groups.
                let d = half::bf16::from_f32(0.125 * 4f32.powi(g as i32) + row as f32 * 0.01);
                packed.extend_from_slice(&d.to_bits().to_le_bytes());
                *slot = d.to_f32();
            }
            for byte in 0..(QKG8_0 / 4) {
                let mut bits = 0u8;
                for lane in 0..4usize {
                    let code = ((row + block + byte + lane) % 3) as u8;
                    bits |= code << (lane * 2);
                    let j = byte * 4 + lane;
                    reference[row] += x[block * QKG8_0 + j] * (code as f32 - 1.0) * d_ref[j / 8];
                }
                packed.push(bits);
            }
        }
    }
    // The packed bytes must decode identically on the host.
    let host = rlx_gguf::g8_dequant::dequant_g8_0(&packed, n * k).unwrap();
    for (row, want) in reference.iter().enumerate() {
        let got: f32 = (0..k).map(|j| x[j] * host[row * k + j]).sum();
        assert!(
            (got - want).abs() < 1e-4,
            "host G8_0 row {row}: {got} vs {want}"
        );
    }
    let mut g = Graph::new("g8_0_decode_gemv");
    let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufG8_0,
        },
        vec![x_in, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Metal).compile(g);
    c.set_param_typed("w", &packed, DType::U8);
    let metal = c.run(&[("x", x.as_slice())]).remove(0);
    let max_abs = reference
        .iter()
        .zip(&metal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs < 2e-3, "G8_0 decode Metal max_abs={max_abs}");
}

/// Fused `PTQ1_0` DECODE GEMV (`m == 1`) vs the CPU reference.
///
/// This kernel is the whole decode budget for `Ternary-Bonsai-2-27B` — the
/// thunk profile puts `dequant_matmul_gguf` at ~90% before it exists and ~74%
/// after — so it runs on every token of every generation. It reads the packed
/// 28-byte blocks straight out of the arena rather than expanding the row to
/// f32, and it resolves PTQ1_0's *staged* element → (byte, base-3 digit) map
/// per lane. A wrong map still produces a well-formed ternary dot product from
/// permuted weights, which is fluent and wrong rather than obviously broken.
///
/// Shapes cover the gate's two constraints (`k % 128`, `n % 8`) and the real
/// model's widths.
#[test]
fn ptq1_0_decode_gemv_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    // `RLX_METAL_PTQ1_0_NSG` is a runtime tuning knob, so every value it
    // accepts has to be correct, not just the default — a sweep that trades
    // a wrong answer for a faster one is not a sweep.
    for nsg in ["", "1", "2", "4", "8"] {
        // SAFETY: single-threaded test; read at encode time.
        if nsg.is_empty() {
            rlx_ir::env::remove("RLX_METAL_PTQ1_0_NSG");
        } else {
            rlx_ir::env::set("RLX_METAL_PTQ1_0_NSG", nsg);
        }
        for (k, n) in [(128usize, 8usize), (256, 16), (512, 64), (1024, 24)] {
            let d = run_case(QuantScheme::GgufPtq1_0, rlx_gguf::GgmlType::PTQ1_0, 1, k, n)
                .expect("metal available");
            assert!(
                d < 1e-3,
                "PTQ1_0 decode GEMV k={k} n={n} NSG={nsg:?} diverges from CPU by {d}"
            );
        }
    }
    rlx_ir::env::remove("RLX_METAL_PTQ1_0_NSG");
}

/// The fused GEMV must agree with the scratch path it replaces.
///
/// `RLX_METAL_PTQ1_0_FUSED_DISABLE=1` selects the old expand-to-f32 +
/// `sgemm` route. Both are Metal, so this isolates the new kernel from any
/// Metal-vs-CPU difference.
#[test]
fn ptq1_0_fused_gemv_matches_the_scratch_path() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let (k, n) = (512usize, 32usize);
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = rlx_gguf::quantize(&w_row, rlx_gguf::GgmlType::PTQ1_0).expect("quantize");
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();

    let mut g = Graph::new("ptq1_gemv");
    let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufPtq1_0,
        },
        vec![x_in, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);

    let run = || -> Vec<f32> {
        let mut c = Session::new(Device::Metal).compile(g.clone());
        c.set_param_typed("w", &packed, DType::U8);
        c.run(&[("x", x.as_slice())]).remove(0)
    };
    let fused = run();
    rlx_ir::env::set("RLX_METAL_PTQ1_0_FUSED_DISABLE", "1");
    let scratch = run();
    rlx_ir::env::remove("RLX_METAL_PTQ1_0_FUSED_DISABLE");

    let worst = fused
        .iter()
        .zip(&scratch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst < 1e-3,
        "fused PTQ1_0 GEMV disagrees with the scratch path by {worst}"
    );
}

/// The non-default integer PTQ1_0 GEMV must compute the same thing.
///
/// `RLX_METAL_PTQ1_0_INT_PIPE=1` selects it (see `dequant_gguf.msl`). It is
/// kept as the A/B reference for the float-pipe default, so it has to stay
/// correct even while it is not the one that runs.
#[test]
fn ptq1_0_int_pipe_gemv_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    rlx_ir::env::set("RLX_METAL_PTQ1_0_INT_PIPE", "1");
    let results: Vec<(usize, usize, Option<f32>)> = [(128usize, 8usize), (512, 64), (1024, 24)]
        .into_iter()
        .map(|(k, n)| {
            (
                k,
                n,
                run_case(QuantScheme::GgufPtq1_0, rlx_gguf::GgmlType::PTQ1_0, 1, k, n),
            )
        })
        .collect();
    rlx_ir::env::remove("RLX_METAL_PTQ1_0_INT_PIPE");
    for (k, n, d) in results {
        let d = d.expect("metal available");
        assert!(d < 1e-3, "integer PTQ1_0 GEMV k={k} n={n} diverges by {d}");
    }
}

/// Microbenchmark + `NSG` sweep for the fused `PTQ1_0` decode GEMV, at
/// Ternary Bonsai 2's real projection shapes.
///
/// Two things make a naive timing loop useless here.
///
/// **Host overhead.** One `Session::run()` costs 0.11-0.19 ms of round trip,
/// which is larger than the kernel at these shapes and varies run to run. So
/// each graph packs `FANOUT` independent GEMVs — distinct `x` inputs against
/// one shared weight, distinct so CSE cannot collapse them into one node —
/// and the overhead is amortised `FANOUT`-fold instead of subtracted.
///
/// **Machine load.** End-to-end decode swings 2x with background jobs, and so
/// does this. Worse, running one variant after another puts that drift on the
/// variable under test: sequential readings claimed NSG=4 was 1.7x faster and
/// NSG=8 2.7x slower, and interleaved both vanished. So `NSG` is a runtime
/// flag (`RLX_METAL_PTQ1_0_NSG`, packed into the kernel's `flags` word) and
/// every round times all variants back to back, keeping the per-variant min.
///
/// `cargo test -p rlx-metal --release --test metal_gguf_dequant_matmul_prefill_parity \
///      ptq1_0_gemv_bandwidth -- --ignored --nocapture`
#[test]
#[ignore = "benchmark, not a correctness check"]
fn ptq1_0_gemv_bandwidth() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    const NSGS: [u64; 3] = [2, 4, 8];
    const ROUNDS: usize = 5;
    const ITERS: usize = 8;
    const FANOUT: usize = 16;

    let shapes: [(usize, usize, &str); 4] = [
        (5120, 10240, "attn_qkv"),
        (6144, 5120, "ssm_out"),
        (5120, 17408, "ffn_up"),
        (17408, 5120, "ffn_down"),
    ];

    let mut best = vec![vec![f64::INFINITY; NSGS.len()]; shapes.len()];
    let mut sessions = Vec::new();
    let mut feeds_owned: Vec<Vec<(String, Vec<f32>)>> = Vec::new();
    let mut nbytes = Vec::new();

    for (k, n, _) in shapes {
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::PTQ1_0).expect("quantize");
        let mut g = Graph::new("ptq1_bench");
        let wp = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let mut outs = Vec::with_capacity(FANOUT);
        let mut fx = Vec::with_capacity(FANOUT);
        for f in 0..FANOUT {
            let name = format!("x{f}");
            let x_in = g.input(&name, Shape::new(&[1, k], DType::F32));
            outs.push(g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufPtq1_0,
                },
                vec![x_in, wp],
                Shape::new(&[1, n], DType::F32),
            ));
            fx.push((
                name,
                (0..k)
                    .map(|i| ((i + f) as f32 * 0.017).sin())
                    .collect::<Vec<f32>>(),
            ));
        }
        g.set_outputs(outs);
        let mut c = Session::new(Device::Metal).compile(g);
        c.set_param_typed("w", &packed, DType::U8);
        nbytes.push(packed.len() as f64 * FANOUT as f64);
        sessions.push(c);
        feeds_owned.push(fx);
    }

    macro_rules! run {
        ($c:expr, $fx:expr) => {{
            let f: Vec<(&str, &[f32])> = $fx
                .iter()
                .map(|(n, v)| (n.as_str(), v.as_slice()))
                .collect();
            let _ = $c.run(&f);
        }};
    }
    for (si, c) in sessions.iter_mut().enumerate() {
        for _ in 0..2 {
            run!(c, feeds_owned[si]);
        }
    }
    for _ in 0..ROUNDS {
        for (ni, nsg) in NSGS.iter().enumerate() {
            rlx_ir::env::set("RLX_METAL_PTQ1_0_NSG", nsg.to_string());
            for (si, c) in sessions.iter_mut().enumerate() {
                let t = std::time::Instant::now();
                for _ in 0..ITERS {
                    run!(c, feeds_owned[si]);
                }
                let dt = t.elapsed().as_secs_f64() / ITERS as f64;
                if dt < best[si][ni] {
                    best[si][ni] = dt;
                }
            }
        }
    }
    rlx_ir::env::remove("RLX_METAL_PTQ1_0_NSG");

    eprintln!(
        "  effective weight GB/s, {FANOUT} GEMVs per run, min of {ROUNDS} interleaved rounds"
    );
    eprint!("  {:<10}", "shape");
    for nsg in NSGS {
        eprint!("   NSG={nsg:<8}");
    }
    eprintln!();
    for (si, (k, n, label)) in shapes.iter().enumerate() {
        eprint!("  {label:<10}");
        for ni in 0..NSGS.len() {
            eprint!("  {:>8.1}   ", nbytes[si] / best[si][ni] / 1e9);
        }
        eprintln!("  (k={k}, n={n})");
    }
}


#[test]
fn gguf_grouped_moe_steel_nvfp4_and_q8_0_match_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let _g1 = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
    let _g2 = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");

    let (seq, topk, k_dim, n_cols, ne) = (10usize, 8usize, 64usize, 64usize, 4usize);
    let m = seq * topk;
    for (scheme, ggml, label) in [
        (QuantScheme::GgufQ8_0, rlx_gguf::GgmlType::Q8_0, "Q8_0"),
        (QuantScheme::GgufNVFP4, rlx_gguf::GgmlType::NVFP4, "NVFP4"),
    ] {
        let mut g = Graph::new(format!("moe_steel_{label}"));
        let x_in = g.input("x", Shape::new(&[seq, k_dim], DType::F32));
        let idx_in = g.input("idx", Shape::new(&[m], DType::F32));
        let w_f32: Vec<f32> = (0..ne * n_cols * k_dim)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let mut packed = Vec::new();
        for e in 0..ne {
            let slice = &w_f32[e * n_cols * k_dim..(e + 1) * n_cols * k_dim];
            let p = rlx_gguf::quantize(slice, ggml).expect("quantize");
            packed.extend_from_slice(&p);
        }
        let w_p = g.param("w", Shape::new(&[packed.len()], DType::U8));


        let xr = g.add_node(
            Op::Reshape { new_shape: vec![seq as i64, 1, k_dim as i64] },
            vec![x_in],
            Shape::new(&[seq, 1, k_dim], DType::F32),
        );
        let tiled = g.add_node(
            Op::Tile { reps: vec![1, topk, 1] },
            vec![xr],
            Shape::new(&[seq, topk, k_dim], DType::F32),
        );
        let xrep = g.add_node(
            Op::Reshape { new_shape: vec![m as i64, k_dim as i64] },
            vec![tiled],
            Shape::new(&[m, k_dim], DType::F32),
        );
        let y = g.add_node(
            Op::DequantGroupedMatMul { scheme },
            vec![xrep, w_p, idx_in],
            Shape::new(&[m, n_cols], DType::F32),
        );
        g.set_outputs(vec![y]);

        let x: Vec<f32> = (0..seq * k_dim).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
        let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % ne) as f32).collect();
        let run = |device: Device| -> Vec<f32> {
            let mut c = Session::new(device).compile(g.clone());
            c.set_param_typed("w", &packed, DType::U8);
            c.run(&[("x", x.as_slice()), ("idx", idx.as_slice())]).pop().unwrap()
        };
        let metal = run(Device::Metal);
        let cpu = run(Device::Cpu);
        let peak = cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 3e-3 * (1.0 + peak);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("moe_steel {label}: peak={peak:.4} max_abs={max_abs:.6e} tol={tol:.6e}");
        assert!(max_abs <= tol, "moe_steel {label} max_abs={max_abs} > tol={tol}");
    }
}

/// Verifies `iq4_xs_mv_routed_f32` (`m = 1, 8, 64`) and
/// `iq4_xs_mm_grouped_f32_sg` (`RLX_METAL_MOE_GEMM=1`, `m = 128`) against CPU
/// `DequantGroupedMatMul` for `GgufIQ4XS`, including out-of-range expert ids.
#[test]
fn iq4_xs_grouped_moe_routed_and_prefill_match_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let experts = 8usize;
    let k = 512usize;
    let n = 128usize;
    let w_row: Vec<f32> = (0..experts * k * n)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let mut packed = Vec::new();
    for e in 0..experts {
        let slab = &w_row[e * k * n..(e + 1) * k * n];
        packed
            .extend(rlx_gguf::quantize(slab, rlx_gguf::GgmlType::IQ4XS).expect("quantize iq4_xs"));
    }

    for (m, gemm_flag) in [
        (1usize, "0"),
        (8usize, "0"),
        (64usize, "0"),
        (128usize, "1"),
    ] {
        let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", gemm_flag);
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

        let mut g = Graph::new("iq4_xs_grouped_moe");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let e_in = g.input("e", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, w, e_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        let valid_rows = if m > 1 { m - 1 } else { m };
        let mut c_metal = Session::new(Device::Metal).compile(g.clone());
        c_metal.set_param_typed("w", &packed, DType::U8);
        let metal = c_metal
            .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
            .remove(0);

        let mut c_cpu = Session::new(Device::Cpu).compile(g.clone());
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
        let cmax = cpu[..valid_rows * n]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "iq4_xs_grouped_moe m={m} k={k} n={n} gemm={gemm_flag}: max_abs={max_abs:.6e} cpu_max={cmax:.4}"
        );
        assert!(
            max_abs < 1e-3 * (1.0 + cmax),
            "iq4_xs_grouped_moe m={m} gemm={gemm_flag} max_abs={max_abs} (cpu_max {cmax})"
        );
        if m > 1 {
            let tail_max = metal[(m - 1) * n..m * n]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            assert!(
                tail_max == 0.0,
                "out-of-range expert row non-zero: {tail_max}"
            );
        }
    }
}

/// Verifies the dense `iq4_xs_mm_f32_sg` GEMM across `m = 16, 64, 128` and
/// non-tile-aligned `n = 70` (`k = 512`) against CPU `DequantMatMul`.
#[test]
fn iq4_xs_dense_prefill_sg_matches_cpu() {
    for m in [16usize, 64, 128] {
        let Some(diff) = run_case(
            QuantScheme::GgufIQ4XS,
            rlx_gguf::GgmlType::IQ4XS,
            m,
            512,
            70,
        ) else {
            return;
        };
        eprintln!("iq4_xs_dense_sg m={m} k=512 n=70: max_abs={diff:.6e}");
        assert!(diff < 1e-2, "iq4_xs_dense_sg m={m} max_abs={diff}");
    }
}

/// Verifies the dense 64x64 simdgroup-MMA `q4k_mm_f32_sg`, `q5k_mm_f32_sg`, and
/// `q6k_mm_f32_sg` GEMMs across `m = 8, 16, 64, 128` and non-tile-aligned `n = 70`
/// (`k = 512`) against CPU `DequantMatMul`.
#[test]
fn kquant_dense_prefill_sg_matches_cpu() {
    for (scheme, ggml, label) in [
        (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "q4k_sg"),
        (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, "q5k_sg"),
        (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, "q6k_sg"),
    ] {
        for m in [8usize, 16, 64, 128] {
            let Some(diff) = run_case(scheme, ggml, m, 512, 70) else {
                return;
            };
            eprintln!("{label} m={m} k=512 n=70: max_abs={diff:.6e}");
            assert!(diff < 1e-2, "{label} m={m} max_abs={diff}");
        }
    }
}

/// Verifies `copy_output_to_handle` and `copy_gpu_handles_from` on `CompiledGraph`
/// via the Metal backend (DFlash2 verify rollback + prefill<->verify handoff path).
#[test]
fn metal_d2d_copy_output_and_gpu_handles_roundtrip() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let ones_data = vec![1.0f32; 4];
    let build_graph = || {
        let mut g = Graph::new("metal_d2d_roundtrip");
        let state = g.input("state", Shape::new(&[4], DType::F32));
        let delta = g.input("delta", Shape::new(&[2], DType::F32));
        let ones = g.param("ones", Shape::new(&[4], DType::F32));
        let sum = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![state, ones],
            Shape::new(&[4], DType::F32),
        );
        let grown = g.add_node(
            Op::Concat { axis: 0 },
            vec![sum, delta],
            Shape::new(&[6], DType::F32),
        );
        g.set_outputs(vec![grown]);
        let mut exe = Session::new(Device::Metal).compile(g);
        exe.set_param("ones", &ones_data);
        exe.bind_gpu_handle("state", &[10.0, 20.0, 30.0, 40.0]);
        exe
    };
    let mut src = build_graph();
    let _ = src.run(&[("delta", &[5.0, 6.0])]);
    assert!(src.copy_output_to_handle("state", 0, 2, 0, 4));
    assert_eq!(
        src.read_gpu_handle("state").unwrap(),
        vec![31.0, 41.0, 5.0, 6.0]
    );

    let mut dst = build_graph();
    assert!(dst.copy_gpu_handles_from(&src, &["state"]));
    assert_eq!(
        dst.read_gpu_handle("state").unwrap(),
        vec![31.0, 41.0, 5.0, 6.0]
    );
}

/// Verifies `sdpa_prefill_hd256` with additive mask (`mask_kind = Bias`, `-1e9` masked tail)
/// matches CPU reference without NaNs or divergence.
#[test]
fn sdpa_prefill_hd256_additive_mask_matches_cpu() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let (b, h, q_len, k_len, d) = (1usize, 2, 16, 64, 256);
    let q: Vec<f32> = (0..b * q_len * h * d)
        .map(|i| ((i as f32) * 0.013).sin() * 0.3)
        .collect();
    let k: Vec<f32> = (0..b * k_len * h * d)
        .map(|i| ((i as f32) * 0.019).cos() * 0.3)
        .collect();
    let v: Vec<f32> = (0..b * k_len * h * d)
        .map(|i| ((i as f32) * 0.023).sin() * 0.4)
        .collect();
    let mut mask = vec![-1e9f32; b * h * q_len * k_len];
    for hi in 0..h {
        for qi in 0..q_len {
            for ki in 0..=(qi + 8).min(k_len - 1) {
                mask[(hi * q_len + qi) * k_len + ki] = 0.0;
            }
        }
    }
    let mut g = Graph::new("sdpa_hd256_mask");
    let qn = g.input("q", Shape::new(&[b, q_len, h * d], DType::F32));
    let kn = g.input("k", Shape::new(&[b, k_len, h * d], DType::F32));
    let vn = g.input("v", Shape::new(&[b, k_len, h * d], DType::F32));
    let mn = g.input("m", Shape::new(&[b, h, q_len, k_len], DType::F32));
    let out = g.add_node(
        Op::Attention {
            num_heads: h,
            head_dim: d,
            v_head_dim: None,
            mask_kind: MaskKind::Bias,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![qn, kn, vn, mn],
        Shape::new(&[b, q_len, h * d], DType::F32),
    );
    g.set_outputs(vec![out]);

    let mut m_exe = Session::new(Device::Metal).compile(g.clone());
    let m_out = m_exe
        .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask)])
        .remove(0);
    let mut c_exe = Session::new(Device::Cpu).compile(g);
    let c_out = c_exe
        .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask)])
        .remove(0);
    let max_abs = c_out
        .iter()
        .zip(&m_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("sdpa_prefill_hd256_mask max_abs={max_abs:.6e}");
    assert!(max_abs < 5e-4, "sdpa_prefill_hd256 max_abs={max_abs}");
}
