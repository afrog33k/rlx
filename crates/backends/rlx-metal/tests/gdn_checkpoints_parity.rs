// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metal `Op::GatedDeltaNet` per-step state checkpoints (`save_checkpoints`) against CPU.

use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn gated_delta_net_save_checkpoints_matches_cpu_direct_and_icb() {
    let _guard = ENV_LOCK.lock().expect("env lock poisoned");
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
