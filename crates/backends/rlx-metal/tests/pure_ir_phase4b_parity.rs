// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Phase 4B pure-IR matcher parity & 1-segment ICB closure checks:
//! - `rlx.metal.gqa_block_attn`
//! - `rlx.metal.dyn_conv`
//! - `rlx.metal.bf16_bias_softcap_argmax`

#![cfg(target_os = "macos")]

use half::bf16;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::PadMode;
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

fn run_both(g: &Graph, inputs: &[(&str, &[f32])]) -> (Vec<f32>, Vec<f32>) {
    let mut cpu = Session::new(Device::Cpu).compile(g.clone());
    let mut cpu_out = cpu.run(inputs);
    let cv = cpu_out.remove(0);

    let mut gpu = Session::new(Device::Metal).compile(g.clone());
    let mut gpu_out = gpu.run(inputs);
    let gv = gpu_out.remove(0);
    (cv, gv)
}

#[test]
fn dyn_conv_matches_cpu_for_k2_and_k4() {
    if rlx_ir::env::skip_unless_device("metal", cfg!(target_os = "macos"), rlx_runtime::is_available(Device::Metal)) {
        return;
    }
    for (b, s, h, k, gsz, side) in [(1usize, 16usize, 64usize, 2usize, 8usize, 0usize), (2, 8, 32, 4, 4, 1)] {
        let ng = h / gsz;
        let mut g = Graph::new("dyn_conv");
        let x = g.input("x", Shape::new(&[b, s, h], DType::F32));
        let delta = g.input("delta", Shape::new(&[b, s, 2 * k * ng], DType::F32));
        let base = g.input("base", Shape::new(&[2, k, h], DType::F32));
        let d = g.reshape_(delta, vec![b as i64, s as i64, 2, k as i64, ng as i64]);
        let mut acc = None;
        for tap in 0..k {
            let shifted = if tap == 0 {
                x
            } else {
                let keep = g.slice_(x, 1, 0, s - tap, 1);
                g.pad_(keep, vec![[0, 0], [tap, 0], [0, 0]], PadMode::Constant(0.0))
            };
            let dt = g.slice_(d, 2, side, 1, 1);
            let dt = g.slice_(dt, 3, tap, 1, 1);
            let dt = g.reshape_(dt, vec![b as i64, s as i64, ng as i64, 1]);
            let dt = g.add_node(
                Op::Expand {
                    target_shape: vec![b as i64, s as i64, ng as i64, gsz as i64],
                },
                vec![dt],
                Shape::new(&[b, s, ng, gsz], DType::F32),
            );
            let dt = g.reshape_(dt, vec![b as i64, s as i64, h as i64]);
            let bt = g.slice_(base, 0, side, 1, 1);
            let bt = g.slice_(bt, 1, tap, 1, 1);
            let bt = g.reshape_(bt, vec![h as i64]);
            let w = g.add(dt, bt);
            let term = g.mul(w, shifted);
            acc = Some(match acc {
                None => term,
                Some(a) => g.add(a, term),
            });
        }
        let y = acc.unwrap();
        g.set_outputs(vec![y]);

        let xv: Vec<f32> = (0..b * s * h).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let dv: Vec<f32> = (0..b * s * 2 * k * ng).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let bv: Vec<f32> = (0..2 * k * h).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();

        let (cv, gv) = run_both(&g, &[("x", &xv), ("delta", &dv), ("base", &bv)]);
        assert_eq!(cv.len(), gv.len());
        let max_err = cv.iter().zip(&gv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "dyn_conv max_err={max_err}");
    }
}

#[test]
fn gqa_block_attn_matches_cpu_with_sparse_mask() {
    if rlx_ir::env::skip_unless_device("metal", cfg!(target_os = "macos"), rlx_runtime::is_available(Device::Metal)) {
        return;
    }
    let batch = 1usize;
    let sq = 16usize;
    let past_s = 64usize;
    let blk_s = 16usize;
    let total = past_s + blk_s;
    let nh = 24usize;
    let nkv = 4usize;
    let group = nh / nkv;
    let hd = 128usize;

    let mut g = Graph::new("gqa_blk");
    let q = g.input("q", Shape::new(&[batch, sq, nh * hd], DType::F32));
    let pk = g.input("pk", Shape::new(&[batch, past_s, nkv * hd], DType::F32));
    let bk = g.input("bk", Shape::new(&[batch, blk_s, nkv * hd], DType::F32));
    let pv = g.input("pv", Shape::new(&[batch, past_s, nkv * hd], DType::F32));
    let bv = g.input("bv", Shape::new(&[batch, blk_s, nkv * hd], DType::F32));
    let mask = g.input("mask", Shape::new(&[batch, total], DType::F32));

    let k_all = g.concat_(vec![pk, bk], 1);
    let v_all = g.concat_(vec![pv, bv], 1);
    let rep = |g: &mut Graph, x| {
        let r = g.reshape_(x, vec![batch as i64, total as i64, nkv as i64, 1, hd as i64]);
        let e = g.add_node(
            Op::Expand {
                target_shape: vec![batch as i64, total as i64, nkv as i64, group as i64, hd as i64],
            },
            vec![r],
            Shape::new(&[batch, total, nkv, group, hd], DType::F32),
        );
        g.reshape_(e, vec![batch as i64, total as i64, (nh * hd) as i64])
    };
    let k_rep = rep(&mut g, k_all);
    let v_rep = rep(&mut g, v_all);
    let attn = g.attention(q, k_rep, v_rep, mask, nh, hd, Shape::new(&[batch, sq, nh * hd], DType::F32));
    g.set_outputs(vec![attn]);

    let mk = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i + seed * 7) % 31) as f32 - 15.0) * 0.04).collect()
    };
    let mask_v: Vec<f32> = (0..total).map(|k| if k < 19 || k >= past_s { 1.0 } else { 0.0 }).collect();

    let qv = mk(batch * sq * nh * hd, 1);
    let pkv = mk(batch * past_s * nkv * hd, 2);
    let bkv = mk(batch * blk_s * nkv * hd, 3);
    let pvv = mk(batch * past_s * nkv * hd, 4);
    let bvv = mk(batch * blk_s * nkv * hd, 5);

    let (cv, gv) = run_both(
        &g,
        &[("q", &qv), ("pk", &pkv), ("bk", &bkv), ("pv", &pvv), ("bv", &bvv), ("mask", &mask_v)],
    );
    let max_err = cv.iter().zip(&gv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_err < 2e-5, "gqa_block_attn max_err={max_err}");
}

#[test]
fn bf16_bias_softcap_argmax_matches_cpu() {
    if rlx_ir::env::skip_unless_device("metal", cfg!(target_os = "macos"), rlx_runtime::is_available(Device::Metal)) {
        return;
    }
    let rank = 128usize;
    let n = 4096usize;
    let cap = 30.0f32;
    let mut g = Graph::new("bf16_bsa");
    let latent = g.input("latent", Shape::new(&[1, rank], DType::F32));
    let mut w_bytes = Vec::with_capacity(2 * rank * n);
    for r in 0..n {
        for c in 0..rank {
            let v = (((r * 13 + c * 7) % 97) as f32 - 48.0) * 0.02;
            w_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
    }
    let w2 = g.add_node(
        Op::Constant { data: w_bytes },
        vec![],
        Shape::new(&[2 * rank * n], DType::U8),
    );
    let base_row = g.input("base_row", Shape::new(&[1, n], DType::F32));
    let w2_b = g.input("w2_b", Shape::new(&[1, n], DType::F32));
    let inv_cap = g.add_node(
        Op::Constant { data: (1.0f32 / cap).to_le_bytes().to_vec() },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let cap_s = g.add_node(
        Op::Constant { data: cap.to_le_bytes().to_vec() },
        vec![],
        Shape::new(&[1], DType::F32),
    );

    let w2_logits = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufBF16,
        },
        vec![latent, w2],
        Shape::new(&[1, n], DType::F32),
    );
    let base_biased = g.add(base_row, w2_b);
    let raw_step = g.add(base_biased, w2_logits);
    let scaled = g.mul(raw_step, inv_cap);
    let th = g.tanh(scaled);
    let scores = g.mul(th, cap_s);
    let pos_id = g.add_node(
        Op::ArgMax {
            axis: 1,
            keep_dim: false,
        },
        vec![scores],
        Shape::new(&[1], DType::F32),
    );
    g.set_outputs(vec![pos_id]);

    let xv: Vec<f32> = (0..rank).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let brv: Vec<f32> = (0..n).map(|i| if i == 2713 { 4.5 } else { ((i % 23) as f32 - 11.0) * 0.1 }).collect();
    let wbv: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();

    let (cv, gv) = run_both(&g, &[("latent", &xv), ("base_row", &brv), ("w2_b", &wbv)]);
    assert_eq!(cv, gv, "argmax mismatch: cpu={cv:?} metal={gv:?}");
    assert_eq!(gv[0], 2713.0);
}

fn make_nvfp4_experts(num_e: usize, out_n: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    let nblocks = k_dim / 64;
    let slab = nblocks * 36 * out_n;
    let mut bytes = Vec::with_capacity(num_e * slab);
    for e in 0..num_e {
        for col in 0..out_n {
            for b in 0..nblocks {
                for sb in 0..4 {
                    let s_byte = 0x30u8 + (((e + col + b + sb + seed) % 9) as u8); // e4m3 positive small scale
                    bytes.push(s_byte);
                }
                for j in 0..32 {
                    let lo = ((e * 7 + col * 3 + b + j + seed) % 16) as u8;
                    let hi = ((e * 5 + col * 11 + b + j + seed + 3) % 16) as u8;
                    bytes.push(lo | (hi << 4));
                }
            }
        }
    }
    bytes
}

fn make_q8_experts(num_e: usize, out_n: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    let nblocks = k_dim / 32;
    let slab = nblocks * 34 * out_n;
    let mut bytes = Vec::with_capacity(num_e * slab);
    for e in 0..num_e {
        for col in 0..out_n {
            for b in 0..nblocks {
                let d = 0.05f32 + 0.01 * (((e + col + b + seed) % 7) as f32);
                bytes.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                for j in 0..32 {
                    let q = (((e * 11 + col * 5 + b * 3 + j + seed) % 15) as i8) - 7;
                    bytes.push(q as u8);
                }
            }
        }
    }
    bytes
}

fn run_grouped_moe_parity(scheme: QuantScheme) {
    let seq = 5usize;
    let h = 64usize;
    let w2_inter = if scheme == QuantScheme::GgufNVFP4 { 64usize } else { 32usize };
    let w13_n = 2 * w2_inter;
    let e_cnt = 12usize;
    let topk = 4usize;

    let mut g = Graph::new("grouped_moe_seq5");
    let x = g.input("x", Shape::new(&[seq, h], DType::F32));
    let w_router = g.input("w_router", Shape::new(&[h, e_cnt], DType::F32));
    let bias = g.input("bias", Shape::new(&[e_cnt], DType::F32));
    let tiny = g.add_node(Op::Constant { data: 1e-6f32.to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));
    let rscale = g.add_node(Op::Constant { data: 2.5f32.to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));
    let gc = g.add_node(Op::Constant { data: 7.0f32.to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));
    let inv_gc = g.add_node(Op::Constant { data: (1.0f32 / 7.0f32).to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));
    let uc = g.add_node(Op::Constant { data: 7.0f32.to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));
    let inv_uc = g.add_node(Op::Constant { data: (1.0f32 / 7.0f32).to_le_bytes().to_vec() }, vec![], Shape::new(&[1], DType::F32));

    let w13_packed = match scheme {
        QuantScheme::GgufNVFP4 => make_nvfp4_experts(e_cnt, w13_n, h, 1),
        QuantScheme::GgufQ8_0 => make_q8_experts(e_cnt, w13_n, h, 1),
        _ => unreachable!(),
    };
    let w2_packed = match scheme {
        QuantScheme::GgufNVFP4 => make_nvfp4_experts(e_cnt, h, w2_inter, 2),
        QuantScheme::GgufQ8_0 => make_q8_experts(e_cnt, h, w2_inter, 2),
        _ => unreachable!(),
    };
    let w13_slab = w13_packed.len() / e_cnt;
    let w2_slab = w2_packed.len() / e_cnt;
    let w13 = g.add_node(Op::Constant { data: w13_packed }, vec![], Shape::new(&[e_cnt, w13_slab], DType::U8));
    let w2 = g.add_node(Op::Constant { data: w2_packed }, vec![], Shape::new(&[e_cnt, w2_slab], DType::U8));

    let logits = g.mm(x, w_router);
    let sig = g.add_node(Op::Activation(rlx_ir::op::Activation::Sigmoid), vec![logits], Shape::new(&[seq, e_cnt], DType::F32));
    let biased = g.add(sig, bias);
    let idx = g.add_node(Op::TopK { k: topk }, vec![biased], Shape::new(&[seq, topk], DType::F32));
    let picked = g.gather_elements(sig, idx, 1);
    let sum = g.add_node(Op::Reduce { op: rlx_ir::op::ReduceOp::Sum, axes: vec![1], keep_dim: true }, vec![picked], Shape::new(&[seq, 1], DType::F32));
    let denom = g.add(sum, tiny);
    let normed = g.div(picked, denom);
    let wts = g.mul(normed, rscale);

    // Tile x [seq, h] -> [seq * topk, h] via Reshape+Expand+Reshape
    let xr = g.reshape_(x, vec![seq as i64, 1, h as i64]);
    let xe = g.add_node(Op::Expand { target_shape: vec![seq as i64, topk as i64, h as i64] }, vec![xr], Shape::new(&[seq, topk, h], DType::F32));
    let x_tiled = g.reshape_(xe, vec![(seq * topk) as i64, h as i64]);
    let idx_flat = g.reshape_(idx, vec![(seq * topk) as i64]);

    let gu = g.add_node(Op::DequantGroupedMatMul { scheme }, vec![x_tiled, w13, idx_flat], Shape::new(&[seq * topk, w13_n], DType::F32));
    let g_part = g.narrow_(gu, 1, 0, w2_inter);
    let u_part = g.narrow_(gu, 1, w2_inter, w2_inter);
    let cap = |g: &mut Graph, v, inv_c, c| {
        let s = g.mul(v, inv_c);
        let t = g.tanh(s);
        g.mul(t, c)
    };
    let g_cap = cap(&mut g, g_part, inv_gc, gc);
    let u_cap = cap(&mut g, u_part, inv_uc, uc);
    let g_sig = g.add_node(Op::Activation(rlx_ir::op::Activation::Sigmoid), vec![g_part], Shape::new(&[seq * topk, w2_inter], DType::F32));
    let gu_prod = g.mul(g_cap, g_sig);
    let act = g.mul(gu_prod, u_cap);

    let w2_out = g.add_node(Op::DequantGroupedMatMul { scheme }, vec![act, w2, idx_flat], Shape::new(&[seq * topk, h], DType::F32));
    let wts_flat = g.reshape_(wts, vec![(seq * topk) as i64, 1]);
    let w2_weighted = g.mul(w2_out, wts_flat);
    let w2_3d = g.reshape_(w2_weighted, vec![seq as i64, topk as i64, h as i64]);
    let out = g.add_node(Op::Reduce { op: rlx_ir::op::ReduceOp::Sum, axes: vec![1], keep_dim: false }, vec![w2_3d], Shape::new(&[seq, h], DType::F32));
    g.set_outputs(vec![out]);

    let xv: Vec<f32> = (0..seq * h).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
    let wrv: Vec<f32> = (0..h * e_cnt).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
    let bv: Vec<f32> = (0..e_cnt).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();

    let (cv, gv) = run_both(&g, &[("x", &xv), ("w_router", &wrv), ("bias", &bv)]);
    let max_abs = cv.iter().zip(&gv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_mag = cv.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
    let rel_err = max_abs / max_mag;
    eprintln!("[parity] grouped MoE {scheme:?}: max_abs={max_abs:.6} max_mag={max_mag:.3} rel_err={rel_err:.2e} cpu[..4]={:?} gpu[..4]={:?}", &cv[..4], &gv[..4]);
    assert!(rel_err < 1e-4, "grouped MoE {scheme:?} rel_err={rel_err} max_abs={max_abs}");
}

#[test]
fn grouped_moe_nvfp4_and_q8_seq5_match_cpu() {
    if rlx_ir::env::skip_unless_device("metal", cfg!(target_os = "macos"), rlx_runtime::is_available(Device::Metal)) {
        return;
    }
    run_grouped_moe_parity(QuantScheme::GgufNVFP4);
    run_grouped_moe_parity(QuantScheme::GgufQ8_0);
}
