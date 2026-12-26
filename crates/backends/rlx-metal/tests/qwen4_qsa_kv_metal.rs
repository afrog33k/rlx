// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parity tests for Metal QSA long-context & Int8 group-64 KV custom ops:
//! - `rlx.qwen4_qsa_append_and_select` (pool + score + radix Top-K, non-ICB & ICB)
//! - `rlx.qwen4_kv_q8_quantize` (U8 packed stage, non-ICB & ICB)
//! - `rlx.qwen4_kv_q8_attend` (`warp` and `split`, `has_qsa=0/1`, `is_int8=0/1`, non-ICB & ICB)
//! - Multi-step `commit_kv_q8_batch` & `commit_qsa_batch` unified-memory commits.

#![cfg(target_os = "macos")]

use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::qwen4_prep::{
    APPLE8_MAX_TG_SMEM_BYTES, OP_QWEN4_KV_Q8_ATTEND, OP_QWEN4_KV_Q8_QUANTIZE,
    OP_QWEN4_QSA_APPEND_AND_SELECT, Qwen4MetalKernelKind, qwen4_kv_attend_use_split,
};
use rlx_runtime::{Device, Session};
use std::sync::{Mutex, MutexGuard};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock_env() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn kv_q8_stage_bytes(s: usize, n_kv: usize, head_dim: usize, group_size: usize) -> usize {
    let groups = head_dim / group_size.max(1);
    let q_blk = (s * n_kv * head_dim).div_ceil(16) * 16;
    let s_blk = (s * n_kv * groups * 2).div_ceil(16) * 16;
    2 * q_blk + 2 * s_blk
}

fn cpu_quantize_q8(
    k: &[f32],
    v: &[f32],
    s: usize,
    n_kv: usize,
    hd: usize,
    gs: usize,
) -> (Vec<i8>, Vec<i8>, Vec<u16>, Vec<u16>, Vec<u8>) {
    let groups = hd / gs;
    let q_blk = (s * n_kv * hd).div_ceil(16) * 16;
    let s_blk = (s * n_kv * groups * 2).div_ceil(16) * 16;
    let mut stage = vec![0u8; 2 * q_blk + 2 * s_blk];
    let mut kq = vec![0i8; s * n_kv * hd];
    let mut vq = vec![0i8; s * n_kv * hd];
    let mut ks = vec![0u16; s * n_kv * groups];
    let mut vs = vec![0u16; s * n_kv * groups];
    for qi in 0..s {
        for h in 0..n_kv {
            for g in 0..groups {
                for (is_v, src, q_out, s_out) in [
                    (false, k, &mut kq, &mut ks),
                    (true, v, &mut vq, &mut vs),
                ] {
                    let row = qi * n_kv + h;
                    let base = row * hd + g * gs;
                    let amax = (0..gs)
                        .map(|t| src[base + t].abs())
                        .fold(0.0f32, f32::max);
                    let sb = half::f16::from_f32(amax / 127.0).to_bits();
                    let sf = half::f16::from_bits(sb).to_f32();
                    s_out[row * groups + g] = sb;
                    let s_byte_off = 2 * q_blk + if is_v { s_blk } else { 0 } + (row * groups + g) * 2;
                    stage[s_byte_off..s_byte_off + 2].copy_from_slice(&sb.to_le_bytes());
                    for t in 0..gs {
                        let q = if sf > 0.0 {
                            (src[base + t] / sf).round_ties_even().clamp(-127.0, 127.0) as i8
                        } else {
                            0
                        };
                        q_out[base + t] = q;
                        let q_byte_off = if is_v { q_blk } else { 0 } + base + t;
                        stage[q_byte_off] = q as u8;
                    }
                }
            }
        }
    }
    (kq, vq, ks, vs, stage)
}

#[allow(clippy::too_many_arguments)]
fn cpu_pool_and_select(
    idx_pooled: &[f32],
    idx_tail: &[f32],
    q3: &[f32],
    k_raw: &[f32],
    k_gain: &[f32],
    cos_b: &[f32],
    sin_b: &[f32],
    pos_0: usize,
    real_len: usize,
    s: usize,
    r: usize,
    nh_idx: usize,
    hd_idx: usize,
    rot_half: usize,
    rope_half: usize,
    k_sel: usize,
    max_blocks_past: usize,
    b_new_max: usize,
    sel_stride: usize,
    eps: f32,
) -> (Vec<u32>, Vec<f32>) {
    let tail_len = if r > 1 { pos_0 % r } else { 0 };
    let tail_start = if r > 1 { (r - 1) - tail_len } else { 0 };
    let n_complete = (tail_len + real_len) / r;
    let mut new_pooled = vec![0.0f32; b_new_max * hd_idx];
    for b in 0..n_complete.min(b_new_max) {
        let mut vals = vec![0.0f32; hd_idx];
        for d in 0..hd_idx {
            let mut acc = 0.0f32;
            for j in 0..r {
                let m = b * r + j;
                acc += if m < tail_len {
                    idx_tail[(tail_start + m) * hd_idx + d]
                } else {
                    k_raw[(m - tail_len) * hd_idx + d]
                };
            }
            vals[d] = acc / (r as f32);
        }
        let mean: f32 = vals.iter().sum::<f32>() / (hd_idx as f32);
        let var: f32 = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (hd_idx as f32);
        let inv_rms = 1.0f32 / (var + mean * mean + eps).sqrt();
        let xn: Vec<f32> = vals
            .iter()
            .enumerate()
            .map(|(d, &v)| v * inv_rms * k_gain[d])
            .collect();
        for d in 0..hd_idx {
            let mut res = xn[d];
            if d < rot_half {
                let c = cos_b[b * rope_half + d];
                let sn = sin_b[b * rope_half + d];
                res = xn[d] * c - xn[d + rot_half] * sn;
            } else if d < rot_half * 2 {
                let dl = d - rot_half;
                let c = cos_b[b * rope_half + dl];
                let sn = sin_b[b * rope_half + dl];
                res = xn[d] * c + xn[dl] * sn;
            }
            new_pooled[b * hd_idx + d] = res;
        }
    }

    let p_past = pos_0 / r;
    let total_blocks = max_blocks_past + b_new_max;
    let mut sel_ids = vec![0u32; s * sel_stride];
    for qi in 0..real_len.min(s) {
        let abs_pos = pos_0 + qi;
        let p_vis = (abs_pos + 1) / r;
        let tail_toks = (abs_pos + 1) % r;
        let row = &mut sel_ids[qi * sel_stride..(qi + 1) * sel_stride];
        if p_vis <= k_sel {
            let n_sel = abs_pos + 1;
            row[0] = n_sel as u32;
            for j in 0..n_sel {
                row[1 + j] = j as u32;
            }
            continue;
        }
        let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
        for b in 0..total_blocks {
            let (abs_b, key): (usize, &[f32]) = if b < max_blocks_past {
                if b >= p_past || b >= p_vis {
                    continue;
                }
                (b, &idx_pooled[b * hd_idx..(b + 1) * hd_idx])
            } else {
                let delta = b - max_blocks_past;
                if p_past + delta >= p_vis {
                    continue;
                }
                (p_past + delta, &new_pooled[delta * hd_idx..(delta + 1) * hd_idx])
            };
            let mut total = 0.0f32;
            for h in 0..nh_idx {
                let qh = &q3[(qi * nh_idx + h) * hd_idx..(qi * nh_idx + h + 1) * hd_idx];
                let dot: f32 = qh.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
                if dot > 0.0 {
                    total += dot;
                }
            }
            let sc = total / (hd_idx as f32).sqrt();
            candidates.push((b, abs_b, sc));
        }
        // Sort descending by score (then ascending b index matching CUDA/Metal tie-breaking)
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for (slot, &(_, abs_b, _)) in candidates.iter().take(k_sel).enumerate() {
            for j in 0..r {
                row[1 + slot * r + j] = (abs_b * r + j) as u32;
            }
        }
        for j in 0..tail_toks {
            row[1 + k_sel * r + j] = (p_vis * r + j) as u32;
        }
        row[0] = (k_sel * r + tail_toks) as u32;
    }
    (sel_ids, new_pooled)
}

#[allow(clippy::too_many_arguments)]
fn cpu_kv_attend(
    q: &[f32],
    past_k: &[f32],
    past_v: &[f32],
    new_k: &[f32],
    new_v: &[f32],
    past_kq: &[i8],
    past_vq: &[i8],
    past_ks: &[u16],
    past_vs: &[u16],
    new_kq: &[i8],
    new_vq: &[i8],
    new_ks: &[u16],
    new_vs: &[u16],
    sel_ids: &[u32],
    pos_0: usize,
    real_len: usize,
    nh: usize,
    n_kv: usize,
    seq_q: usize,
    hd: usize,
    gs: usize,
    sel_stride: usize,
    has_qsa: bool,
    is_int8: bool,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_q * nh * hd];
    let groups = hd / gs.max(1);
    let kv_group = nh / n_kv;
    for qi in 0..real_len.min(seq_q) {
        let sel_row = &sel_ids[qi * sel_stride..(qi + 1) * sel_stride];
        let n_sel = if has_qsa {
            sel_row[0] as usize
        } else {
            pos_0 + qi + 1
        };
        for h in 0..nh {
            let kvh = h / kv_group;
            let qh = &q[(qi * nh + h) * hd..(qi * nh + h + 1) * hd];
            let mut logits = Vec::with_capacity(n_sel);
            for j in 0..n_sel {
                let cell = if has_qsa { sel_row[1 + j] as usize } else { j };
                let is_new = cell >= pos_0;
                let r_idx = if is_new { cell - pos_0 } else { cell };
                let head_row = r_idx * n_kv + kvh;
                let dot: f32 = if is_int8 {
                    let kr = if is_new {
                        &new_kq[head_row * hd..(head_row + 1) * hd]
                    } else {
                        &past_kq[head_row * hd..(head_row + 1) * hd]
                    };
                    let ksr = if is_new {
                        &new_ks[head_row * groups..(head_row + 1) * groups]
                    } else {
                        &past_ks[head_row * groups..(head_row + 1) * groups]
                    };
                    (0..hd)
                        .map(|d| {
                            let ks = half::f16::from_bits(ksr[d / gs]).to_f32();
                            qh[d] * (kr[d] as f32 * ks)
                        })
                        .sum()
                } else {
                    let kr = if is_new {
                        &new_k[head_row * hd..(head_row + 1) * hd]
                    } else {
                        &past_k[head_row * hd..(head_row + 1) * hd]
                    };
                    qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum()
                };
                logits.push(dot * scale);
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let out_row = &mut out[(qi * nh + h) * hd..(qi * nh + h + 1) * hd];
            for (j, &ew) in exps.iter().enumerate() {
                let w = ew * inv_l;
                let cell = if has_qsa { sel_row[1 + j] as usize } else { j };
                let is_new = cell >= pos_0;
                let r_idx = if is_new { cell - pos_0 } else { cell };
                let head_row = r_idx * n_kv + kvh;
                if is_int8 {
                    let vr = if is_new {
                        &new_vq[head_row * hd..(head_row + 1) * hd]
                    } else {
                        &past_vq[head_row * hd..(head_row + 1) * hd]
                    };
                    let vsr = if is_new {
                        &new_vs[head_row * groups..(head_row + 1) * groups]
                    } else {
                        &past_vs[head_row * groups..(head_row + 1) * groups]
                    };
                    for d in 0..hd {
                        let vs = half::f16::from_bits(vsr[d / gs]).to_f32();
                        out_row[d] += w * (vr[d] as f32 * vs);
                    }
                } else {
                    let vr = if is_new {
                        &new_v[head_row * hd..(head_row + 1) * hd]
                    } else {
                        &past_v[head_row * hd..(head_row + 1) * hd]
                    };
                    for d in 0..hd {
                        out_row[d] += w * vr[d];
                    }
                }
            }
        }
    }
    out
}

#[test]
fn qwen4_qsa_kv_metal_apple8_invariants() {
    for kind in [
        Qwen4MetalKernelKind::QsaPoolBlocks,
        Qwen4MetalKernelKind::QsaScoreBlocks,
        Qwen4MetalKernelKind::QsaSelectTopk,
        Qwen4MetalKernelKind::KvQuantizeQ8,
        Qwen4MetalKernelKind::KvAttendQ8Warp,
        Qwen4MetalKernelKind::KvAttendQ8Split,
        Qwen4MetalKernelKind::KvAttendQ8WarpGqa4,
        Qwen4MetalKernelKind::KvAttendQ8SplitGqa4,
    ] {
        assert!(kind.supports_icb(), "{} must support ICB", kind.kernel_name());
        assert!(
            kind.is_apple8_safe(),
            "{} TG smem {} exceeds {APPLE8_MAX_TG_SMEM_BYTES}",
            kind.kernel_name(),
            kind.tg_smem_bytes()
        );
    }
    assert!(qwen4_kv_attend_use_split(1, 256, 256));
    assert!(qwen4_kv_attend_use_split(8, 512, 256));
    assert!(!qwen4_kv_attend_use_split(32, 512, 256));
    assert!(!qwen4_kv_attend_use_split(4, 128, 256));
    assert!(rlx_metal::qwen4_prep::qwen4_kv_attend_use_gqa4(16, 2, 256, 64, 1));
    assert!(rlx_metal::qwen4_prep::qwen4_kv_attend_use_gqa4(16, 2, 256, 0, 0));
    assert!(!rlx_metal::qwen4_prep::qwen4_kv_attend_use_gqa4(4, 2, 256, 64, 1));
    assert!(!rlx_metal::qwen4_prep::qwen4_kv_attend_use_gqa4(16, 2, 128, 64, 1));
}

#[test]
fn metal_qsa_quant_attend_matches_cpu_warp_split_and_icb() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    // Exercise both warp (max_cells < 256 / seq_q > 16) and split (max_cells >= 256, seq_q <= 16),
    // both F32 & Int8 KV, both dense (has_qsa=false) & QSA sparse (has_qsa=true), and ICB 0/1.
    let configs = [
        // (cap, s, pos_0, real_len, nh, n_kv, hd, r, k_sel, has_qsa, is_int8, weight_split, icb)
        (96usize, 8usize, 29usize, 6usize, 8usize, 2usize, 128usize, 4usize, 3usize, true, true, "0", "0"),
        (96, 8, 29, 6, 8, 2, 128, 4, 3, true, true, "16", "1"),
        (96, 8, 29, 6, 8, 2, 128, 4, 3, true, false, "0", "1"),
        (320, 4, 270, 4, 8, 2, 256, 4, 8, true, true, "16", "0"),
        (320, 4, 270, 4, 8, 2, 256, 4, 8, true, true, "16", "1"),
        (320, 1, 280, 1, 8, 2, 256, 4, 8, false, true, "0", "1"),
        (128, 32, 48, 24, 4, 2, 128, 4, 4, true, true, "0", "1"),
    ];

    for (cap, s, pos_0, real_len, nh, n_kv, hd, r, k_sel, has_qsa, is_int8, wsplit, icb_flag) in
        configs
    {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let _ws = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", wsplit);

        let gs = 64usize;
        let groups = hd / gs;
        let nh_idx = 2usize;
        let hd_idx = 64usize;
        let rot_half = 16usize;
        let rope_half = 32usize;
        let max_blocks_past = cap / r;
        let b_new_max = (s + r - 1) / r + 1;
        let max_sel = k_sel * r + r.saturating_sub(1);
        let sel_stride = (1 + max_sel).div_ceil(4) * 4;
        let qsa_out_elems = s * sel_stride + b_new_max * hd_idx;
        let max_cells = if has_qsa {
            k_sel * r + r.saturating_sub(1)
        } else {
            cap + s
        };
        let eps = 1e-6f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut g = Graph::new("qsa_kv_metal_parity");
        let q_in = g.input("q", Shape::new(&[1, s, nh * hd], DType::F32));
        let k_cur = g.input("k_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
        let v_cur = g.input("v_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
        let ctrl_in = g.input("ctrl", Shape::new(&[4], DType::F32));

        let pooled_in = g.input(
            "idx_pooled",
            Shape::new(&[1, max_blocks_past.max(1), hd_idx], DType::F32),
        );
        let tail_in = g.input(
            "idx_tail",
            Shape::new(&[1, r.saturating_sub(1).max(1), hd_idx], DType::F32),
        );
        let q3_in = g.input("q3", Shape::new(&[s, nh_idx, hd_idx], DType::F32));
        let k_raw_in = g.input("k_raw", Shape::new(&[s, hd_idx], DType::F32));
        let k_gain_p = g.param("k_gain", Shape::new(&[hd_idx], DType::F32));
        let cos_b_in = g.input("cos_b", Shape::new(&[b_new_max, rope_half], DType::F32));
        let sin_b_in = g.input("sin_b", Shape::new(&[b_new_max, rope_half], DType::F32));

        // Add an identity add-0 thunk so ICB builds a >=2-thunk segment reliably.
        let zero_c = g.add_node(
            Op::Constant {
                data: 0.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let q_scaled = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![q_in, zero_c],
            Shape::new(&[1, s, nh * hd], DType::F32),
        );

        let mut qsa_attrs = Vec::with_capacity(36);
        for v in [
            s as u32,
            r as u32,
            nh_idx as u32,
            hd_idx as u32,
            rot_half as u32,
            k_sel as u32,
            max_blocks_past as u32,
            b_new_max as u32,
        ] {
            qsa_attrs.extend_from_slice(&v.to_le_bytes());
        }
        qsa_attrs.extend_from_slice(&eps.to_le_bytes());
        let qsa_out = g.add_node(
            Op::Custom {
                name: OP_QWEN4_QSA_APPEND_AND_SELECT.to_string(),
                num_inputs: 8,
                attrs: qsa_attrs,
            },
            vec![
                pooled_in, tail_in, q3_in, k_raw_in, k_gain_p, cos_b_in, sin_b_in, ctrl_in,
            ],
            Shape::new(&[qsa_out_elems], DType::F32),
        );

        let sel_node = if has_qsa { qsa_out } else { ctrl_in };
        let mut attend_attrs = Vec::with_capacity(40);
        for v in [
            nh as u32,
            n_kv as u32,
            s as u32,
            hd as u32,
            if is_int8 { gs as u32 } else { 1u32 },
            if has_qsa { sel_stride as u32 } else { 1u32 },
            u32::from(has_qsa),
            u32::from(is_int8),
            max_cells as u32,
        ] {
            attend_attrs.extend_from_slice(&v.to_le_bytes());
        }
        attend_attrs.extend_from_slice(&scale.to_le_bytes());

        let (past_k, past_v, k_aux, v_aux, stage_opt, attn_inputs) = if is_int8 {
            let pk = g.input("past_kq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
            let pv = g.input("past_vq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
            let pks = g.input("past_ks", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
            let pvs = g.input("past_vs", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
            let mut qattrs = Vec::with_capacity(16);
            for v in [s as u32, n_kv as u32, hd as u32, gs as u32] {
                qattrs.extend_from_slice(&v.to_le_bytes());
            }
            let st_bytes = kv_q8_stage_bytes(s, n_kv, hd, gs);
            let st = g.add_node(
                Op::Custom {
                    name: OP_QWEN4_KV_Q8_QUANTIZE.to_string(),
                    num_inputs: 2,
                    attrs: qattrs,
                },
                vec![k_cur, v_cur],
                Shape::new(&[st_bytes], DType::U8),
            );
            (
                Some(pk),
                Some(pv),
                Some(pks),
                Some(pvs),
                Some(st),
                vec![q_scaled, pk, pv, pks, pvs, st, sel_node, ctrl_in],
            )
        } else {
            let pk = g.input("past_k", Shape::new(&[1, cap, n_kv * hd], DType::F32));
            let pv = g.input("past_v", Shape::new(&[1, cap, n_kv * hd], DType::F32));
            (
                Some(pk),
                Some(pv),
                None,
                None,
                None,
                vec![q_scaled, pk, pv, k_cur, v_cur, q_scaled, sel_node, ctrl_in],
            )
        };
        let _ = (past_k, past_v, k_aux, v_aux);

        let y = g.add_node(
            Op::Custom {
                name: OP_QWEN4_KV_Q8_ATTEND.to_string(),
                num_inputs: 8,
                attrs: attend_attrs,
            },
            attn_inputs,
            Shape::new(&[1, s, nh * hd], DType::F32),
        );
        if let Some(st) = stage_opt {
            g.set_outputs(vec![y, qsa_out, st]);
        } else {
            g.set_outputs(vec![y, qsa_out]);
        }

        let k_gain_v: Vec<f32> = (0..hd_idx)
            .map(|i| 0.8 + ((i % 13) as f32) * 0.05)
            .collect();
        let q_v: Vec<f32> = (0..s * nh * hd)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let k_cur_v: Vec<f32> = (0..s * n_kv * hd)
            .map(|i| ((i as f32) * 0.023 + 0.3).cos() * 0.5)
            .collect();
        let v_cur_v: Vec<f32> = (0..s * n_kv * hd)
            .map(|i| ((i as f32) * 0.019 - 0.2).sin() * 0.5)
            .collect();
        let past_k_f32: Vec<f32> = (0..cap * n_kv * hd)
            .map(|i| ((i as f32) * 0.011 + 0.1).sin() * 0.4)
            .collect();
        let past_v_f32: Vec<f32> = (0..cap * n_kv * hd)
            .map(|i| ((i as f32) * 0.015 - 0.4).cos() * 0.4)
            .collect();
        let pooled_v: Vec<f32> = (0..max_blocks_past * hd_idx)
            .map(|i| ((i as f32) * 0.029).sin() * 0.6)
            .collect();
        let tail_v: Vec<f32> = (0..r.saturating_sub(1) * hd_idx)
            .map(|i| ((i as f32) * 0.037).cos() * 0.5)
            .collect();
        let q3_v: Vec<f32> = (0..s * nh_idx * hd_idx)
            .map(|i| ((i as f32) * 0.041).sin() * 0.7 + 0.2)
            .collect();
        let k_raw_v: Vec<f32> = (0..s * hd_idx)
            .map(|i| ((i as f32) * 0.053).cos() * 0.5)
            .collect();
        let cos_b_v: Vec<f32> = (0..b_new_max * rope_half)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let sin_b_v: Vec<f32> = (0..b_new_max * rope_half)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let ctrl_v = [pos_0 as f32, real_len as f32, 0.0, 0.0];

        let (past_kq, past_vq, past_ks, past_vs, _) =
            cpu_quantize_q8(&past_k_f32, &past_v_f32, cap, n_kv, hd, gs);
        let (new_kq, new_vq, new_ks, new_vs, exp_stage) =
            cpu_quantize_q8(&k_cur_v, &v_cur_v, s, n_kv, hd, gs);
        let (exp_sel, exp_new_pooled) = cpu_pool_and_select(
            &pooled_v,
            &tail_v,
            &q3_v,
            &k_raw_v,
            &k_gain_v,
            &cos_b_v,
            &sin_b_v,
            pos_0,
            real_len,
            s,
            r,
            nh_idx,
            hd_idx,
            rot_half,
            rope_half,
            k_sel,
            max_blocks_past,
            b_new_max,
            sel_stride,
            eps,
        );
        let exp_y = cpu_kv_attend(
            &q_v,
            &past_k_f32,
            &past_v_f32,
            &k_cur_v,
            &v_cur_v,
            &past_kq,
            &past_vq,
            &past_ks,
            &past_vs,
            &new_kq,
            &new_vq,
            &new_ks,
            &new_vs,
            &exp_sel,
            pos_0,
            real_len,
            nh,
            n_kv,
            s,
            hd,
            gs,
            sel_stride,
            has_qsa,
            is_int8,
            scale,
        );

        let mut exe = Session::new(Device::Metal).compile(g);
        exe.set_param("k_gain", &k_gain_v);
        exe.finalize_params();

        let past_kq_f32: Vec<f32> = past_kq.iter().map(|&b| b as f32).collect();
        let past_vq_f32: Vec<f32> = past_vq.iter().map(|&b| b as f32).collect();
        let past_ks_bytes: Vec<f32> = past_ks
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .map(|b| b as f32)
            .collect();
        let past_vs_bytes: Vec<f32> = past_vs
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .map(|b| b as f32)
            .collect();

        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("q", q_v.as_slice()),
            ("k_cur", k_cur_v.as_slice()),
            ("v_cur", v_cur_v.as_slice()),
            ("ctrl", ctrl_v.as_slice()),
            ("idx_pooled", pooled_v.as_slice()),
            ("idx_tail", tail_v.as_slice()),
            ("q3", q3_v.as_slice()),
            ("k_raw", k_raw_v.as_slice()),
            ("cos_b", cos_b_v.as_slice()),
            ("sin_b", sin_b_v.as_slice()),
        ];
        if is_int8 {
            inputs.extend_from_slice(&[
                ("past_kq", past_kq_f32.as_slice()),
                ("past_vq", past_vq_f32.as_slice()),
                ("past_ks", past_ks_bytes.as_slice()),
                ("past_vs", past_vs_bytes.as_slice()),
            ]);
        } else {
            inputs.extend_from_slice(&[
                ("past_k", past_k_f32.as_slice()),
                ("past_v", past_v_f32.as_slice()),
            ]);
        }

        let outs = exe.run(&inputs);
        let got_y = &outs[0];
        let got_qsa = &outs[1];

        let max_y_diff = got_y
            .iter()
            .zip(exp_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_y_diff < 1e-4,
            "attend mismatch max_diff={max_y_diff} (cap={cap}, s={s}, has_qsa={has_qsa}, is_int8={is_int8}, icb={icb_flag})"
        );

        let sel_u32: Vec<u32> = got_qsa[..s * sel_stride]
            .iter()
            .map(|f| f.to_bits())
            .collect();
        for qi in 0..real_len {
            let row_got = &sel_u32[qi * sel_stride..(qi + 1) * sel_stride];
            let row_exp = &exp_sel[qi * sel_stride..(qi + 1) * sel_stride];
            let n = row_exp[0] as usize;
            assert_eq!(row_got[0], row_exp[0], "sel count mismatch at qi={qi}");
            let mut got_ids = row_got[1..1 + n].to_vec();
            let mut exp_ids = row_exp[1..1 + n].to_vec();
            got_ids.sort_unstable();
            exp_ids.sort_unstable();
            assert_eq!(
                got_ids, exp_ids,
                "sel ids set mismatch at qi={qi} (icb={icb_flag})"
            );
        }

        let got_pool = &got_qsa[s * sel_stride..];
        let max_pool_diff = got_pool
            .iter()
            .zip(exp_new_pooled.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_pool_diff < 1e-5,
            "qsa pool mismatch max_diff={max_pool_diff} (icb={icb_flag})"
        );

        if is_int8 {
            let got_stage: Vec<u8> = outs[2].iter().map(|&f| f as u8).collect();
            // Compare quantized bytes & scales up to logical layout (padding holes ignored).
            let q_blk = (s * n_kv * hd).div_ceil(16) * 16;
            let s_blk = (s * n_kv * groups * 2).div_ceil(16) * 16;
            assert_eq!(got_stage[..s * n_kv * hd], exp_stage[..s * n_kv * hd], "k_q mismatch");
            assert_eq!(
                got_stage[q_blk..q_blk + s * n_kv * hd],
                exp_stage[q_blk..q_blk + s * n_kv * hd],
                "v_q mismatch"
            );
            assert_eq!(
                got_stage[2 * q_blk..2 * q_blk + s * n_kv * groups * 2],
                exp_stage[2 * q_blk..2 * q_blk + s * n_kv * groups * 2],
                "k_scale mismatch"
            );
            assert_eq!(
                got_stage[2 * q_blk + s_blk..2 * q_blk + s_blk + s * n_kv * groups * 2],
                exp_stage[2 * q_blk + s_blk..2 * q_blk + s_blk + s * n_kv * groups * 2],
                "v_scale mismatch"
            );
        }
    }
}

#[test]
fn metal_commit_kv_q8_and_qsa_batch_roundtrip() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let cap = 32usize;
    let s = 3usize;
    let r = 4usize;
    let nh = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let gs = 64usize;
    let groups = hd / gs;
    let nh_idx = 2usize;
    let hd_idx = 64usize;
    let rot_half = 16usize;
    let rope_half = 32usize;
    let k_sel = 2usize;
    let max_blocks_past = cap / r;
    let b_new_max = (s + r - 1) / r + 1;
    let sel_stride = (1 + k_sel * r + r - 1).div_ceil(4) * 4;
    let max_cells = k_sel * r + r - 1;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let mut g = Graph::new("qsa_kv_commit_roundtrip");
    let q_in = g.input("q", Shape::new(&[1, s, nh * hd], DType::F32));
    let k_cur = g.input("k_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
    let v_cur = g.input("v_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
    let past_kq = g.input("past_kq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
    let past_vq = g.input("past_vq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
    let past_ks = g.input("past_ks", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
    let past_vs = g.input("past_vs", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
    let pooled_in = g.input(
        "idx_pooled",
        Shape::new(&[1, max_blocks_past, hd_idx], DType::F32),
    );
    let tail_in = g.input(
        "idx_tail",
        Shape::new(&[1, r - 1, hd_idx], DType::F32),
    );
    let q3_in = g.input("q3", Shape::new(&[s, nh_idx, hd_idx], DType::F32));
    let k_raw_in = g.input("k_raw", Shape::new(&[s, hd_idx], DType::F32));
    let k_gain_p = g.param("k_gain", Shape::new(&[hd_idx], DType::F32));
    let cos_b_in = g.input("cos_b", Shape::new(&[b_new_max, rope_half], DType::F32));
    let sin_b_in = g.input("sin_b", Shape::new(&[b_new_max, rope_half], DType::F32));
    let ctrl_in = g.input("ctrl", Shape::new(&[4], DType::F32));

    let zero_c = g.add_node(
        Op::Constant {
            data: 0.0f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let k_raw_copy = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![k_raw_in, zero_c],
        Shape::new(&[s, hd_idx], DType::F32),
    );
    let mut qsa_attrs = Vec::with_capacity(36);
    for v in [
        s as u32,
        r as u32,
        nh_idx as u32,
        hd_idx as u32,
        rot_half as u32,
        k_sel as u32,
        max_blocks_past as u32,
        b_new_max as u32,
    ] {
        qsa_attrs.extend_from_slice(&v.to_le_bytes());
    }
    qsa_attrs.extend_from_slice(&eps.to_le_bytes());
    let qsa_out = g.add_node(
        Op::Custom {
            name: OP_QWEN4_QSA_APPEND_AND_SELECT.to_string(),
            num_inputs: 8,
            attrs: qsa_attrs,
        },
        vec![
            pooled_in, tail_in, q3_in, k_raw_copy, k_gain_p, cos_b_in, sin_b_in, ctrl_in,
        ],
        Shape::new(&[s * sel_stride + b_new_max * hd_idx], DType::F32),
    );
    let mut qattrs = Vec::with_capacity(16);
    for v in [s as u32, n_kv as u32, hd as u32, gs as u32] {
        qattrs.extend_from_slice(&v.to_le_bytes());
    }
    let stage = g.add_node(
        Op::Custom {
            name: OP_QWEN4_KV_Q8_QUANTIZE.to_string(),
            num_inputs: 2,
            attrs: qattrs,
        },
        vec![k_cur, v_cur],
        Shape::new(&[kv_q8_stage_bytes(s, n_kv, hd, gs)], DType::U8),
    );
    let mut a_attrs = Vec::with_capacity(40);
    for v in [
        nh as u32,
        n_kv as u32,
        s as u32,
        hd as u32,
        gs as u32,
        sel_stride as u32,
        1u32,
        1u32,
        max_cells as u32,
    ] {
        a_attrs.extend_from_slice(&v.to_le_bytes());
    }
    a_attrs.extend_from_slice(&scale.to_le_bytes());
    let y = g.add_node(
        Op::Custom {
            name: OP_QWEN4_KV_Q8_ATTEND.to_string(),
            num_inputs: 8,
            attrs: a_attrs,
        },
        vec![q_in, past_kq, past_vq, past_ks, past_vs, stage, qsa_out, ctrl_in],
        Shape::new(&[1, s, nh * hd], DType::F32),
    );
    g.set_outputs(vec![y, stage, qsa_out, k_raw_copy]);

    let mut exe = Session::new(Device::Metal).compile(g);
    let k_gain_v = vec![1.0f32; hd_idx];
    exe.set_param("k_gain", &k_gain_v);
    exe.finalize_params();
    for hn in ["past_kq", "past_vq", "past_ks", "past_vs", "idx_pooled", "idx_tail"] {
        assert!(exe.prepare_resident_gpu_handle(hn), "prep {hn}");
    }

    // Step through multiple chunk sizes across r=4 boundaries (pos 0->2->5->8->10) and verify against CPU!
    let mut host_k_all = Vec::<f32>::new();
    let mut host_v_all = Vec::<f32>::new();
    let mut host_kraw_all = Vec::<f32>::new();
    let mut pos = 0usize;
    let cos_one = vec![1.0f32; b_new_max * rope_half];
    let sin_one = vec![0.0f32; b_new_max * rope_half];
    for (step_idx, commit) in [2usize, 3, 3, 2].iter().copied().enumerate() {
        let q_v: Vec<f32> = (0..s * nh * hd)
            .map(|i| (((i + step_idx * 17) as f32) * 0.021).sin() * 0.3)
            .collect();
        let kc_v: Vec<f32> = (0..s * n_kv * hd)
            .map(|i| (((i + step_idx * 29) as f32) * 0.031).cos() * 0.4)
            .collect();
        let vc_v: Vec<f32> = (0..s * n_kv * hd)
            .map(|i| (((i + step_idx * 37) as f32) * 0.017).sin() * 0.4)
            .collect();
        let q3_v: Vec<f32> = (0..s * nh_idx * hd_idx)
            .map(|i| (((i + step_idx * 11) as f32) * 0.027).sin() * 0.5)
            .collect();
        let kr_v: Vec<f32> = (0..s * hd_idx)
            .map(|i| (((i + step_idx * 43) as f32) * 0.019).cos() * 0.5)
            .collect();
        let ctrl_v = [pos as f32, commit as f32, 0.0, 0.0];

        let outs = exe.run_read_outputs(
            &[
                ("q", &q_v),
                ("k_cur", &kc_v),
                ("v_cur", &vc_v),
                ("q3", &q3_v),
                ("k_raw", &kr_v),
                ("cos_b", &cos_one),
                ("sin_b", &sin_one),
                ("ctrl", &ctrl_v),
            ],
            Some(&[0]),
        );
        let got_y = &outs[0];

        // CPU reference for current step before committing:
        let (past_kq, past_vq, past_ks, past_vs, _) = if pos > 0 {
            cpu_quantize_q8(&host_k_all, &host_v_all, pos, n_kv, hd, gs)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let (new_kq, new_vq, new_ks, new_vs, _) =
            cpu_quantize_q8(&kc_v, &vc_v, s, n_kv, hd, gs);
        let mut cpu_pooled = vec![0.0f32; max_blocks_past * hd_idx];
        let full_blocks = pos / r;
        for b in 0..full_blocks {
            let mut vals = vec![0.0f32; hd_idx];
            for j in 0..r {
                for d in 0..hd_idx {
                    vals[d] += host_kraw_all[(b * r + j) * hd_idx + d] / (r as f32);
                }
            }
            let mean: f32 = vals.iter().sum::<f32>() / (hd_idx as f32);
            let var: f32 = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (hd_idx as f32);
            let inv_rms = 1.0f32 / (var + mean * mean + eps).sqrt();
            for d in 0..hd_idx {
                cpu_pooled[b * hd_idx + d] = vals[d] * inv_rms * k_gain_v[d];
            }
        }
        let tail_len = pos % r;
        let mut cpu_tail = vec![0.0f32; (r - 1) * hd_idx];
        let tail_start = (r - 1) - tail_len;
        for j in 0..tail_len {
            let src_row = full_blocks * r + j;
            cpu_tail[(tail_start + j) * hd_idx..(tail_start + j + 1) * hd_idx]
                .copy_from_slice(&host_kraw_all[src_row * hd_idx..(src_row + 1) * hd_idx]);
        }
        let (exp_sel, _) = cpu_pool_and_select(
            &cpu_pooled,
            &cpu_tail,
            &q3_v,
            &kr_v,
            &k_gain_v,
            &cos_one,
            &sin_one,
            pos,
            commit,
            s,
            r,
            nh_idx,
            hd_idx,
            rot_half,
            rope_half,
            k_sel,
            max_blocks_past,
            b_new_max,
            sel_stride,
            eps,
        );
        let exp_y = cpu_kv_attend(
            &q_v,
            &[],
            &[],
            &[],
            &[],
            &past_kq,
            &past_vq,
            &past_ks,
            &past_vs,
            &new_kq,
            &new_vq,
            &new_ks,
            &new_vs,
            &exp_sel,
            pos,
            commit,
            nh,
            n_kv,
            s,
            hd,
            gs,
            sel_stride,
            true,
            true,
            scale,
        );
        let diff: f32 = got_y[..commit * nh * hd]
            .iter()
            .zip(&exp_y[..commit * nh * hd])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff < 1e-4,
            "multi-step roundtrip step={step_idx} pos={pos} commit={commit} max_diff={diff}"
        );

        assert!(exe.commit_kv_q8_batch(
            &[(1, "past_kq", "past_vq", "past_ks", "past_vs")],
            pos,
            commit,
            s,
            n_kv * hd,
            n_kv * groups * 2,
        ));
        assert!(exe.commit_qsa_batch(
            &[(2, 3, "idx_pooled", "idx_tail")],
            pos,
            commit,
            s,
            r,
            hd_idx,
            sel_stride,
        ));
        host_k_all.extend_from_slice(&kc_v[..commit * n_kv * hd]);
        host_v_all.extend_from_slice(&vc_v[..commit * n_kv * hd]);
        host_kraw_all.extend_from_slice(&kr_v[..commit * hd_idx]);
        pos += commit;
    }
}

#[test]
fn metal_qwen4_kv_attend_hd256_gqa4_f32_and_int8_parity() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    // Exact Qwen4-35B-A3B head geometry (nh=16, n_kv=2, hd=256, gs=64) across:
    // - seq_q=1,  max_cells=512 (1-head hd256 split path, F32 & Int8)
    // - seq_q=8,  max_cells=512 (split_gqa4 verify path, F32 & Int8)
    // - seq_q=24, max_cells=512 (warp_gqa4 prefill path, F32 & Int8)
    let cases = [
        (320usize, 1usize, 280usize, 1usize, false, false, "0"),
        (320, 1, 280, 1, true, true, "1"),
        (320, 8, 270, 6, true, false, "1"),
        (320, 8, 270, 6, true, true, "1"),
        (320, 24, 260, 20, true, false, "0"),
        (320, 24, 260, 20, true, true, "1"),
    ];

    for (cap, s, pos_0, real_len, has_qsa, is_int8, icb_flag) in cases {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let nh = 16usize;
        let n_kv = 2usize;
        let hd = 256usize;
        let gs = 64usize;
        let groups = hd / gs;
        let r = 4usize;
        let k_sel = 8usize;
        let nh_idx = 2usize;
        let hd_idx = 64usize;
        let rot_half = 16usize;
        let rope_half = 32usize;
        let max_blocks_past = cap / r;
        let b_new_max = (s + r - 1) / r + 1;
        let max_sel = k_sel * r + r.saturating_sub(1);
        let sel_stride = (1 + max_sel).div_ceil(4) * 4;
        let qsa_out_elems = s * sel_stride + b_new_max * hd_idx;
        let max_cells = if has_qsa {
            k_sel * r + r.saturating_sub(1)
        } else {
            cap + s
        };
        let eps = 1e-6f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut g = Graph::new("qwen4_hd256_gqa4_parity");
        let q_in = g.input("q", Shape::new(&[1, s, nh * hd], DType::F32));
        let k_cur = g.input("k_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
        let v_cur = g.input("v_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
        let ctrl_in = g.input("ctrl", Shape::new(&[4], DType::F32));
        let pooled_in = g.input("idx_pooled", Shape::new(&[1, max_blocks_past, hd_idx], DType::F32));
        let tail_in = g.input("idx_tail", Shape::new(&[1, r - 1, hd_idx], DType::F32));
        let q3_in = g.input("q3", Shape::new(&[s, nh_idx, hd_idx], DType::F32));
        let k_raw_in = g.input("k_raw", Shape::new(&[s, hd_idx], DType::F32));
        let k_gain_p = g.param("k_gain", Shape::new(&[hd_idx], DType::F32));
        let cos_b_in = g.input("cos_b", Shape::new(&[b_new_max, rope_half], DType::F32));
        let sin_b_in = g.input("sin_b", Shape::new(&[b_new_max, rope_half], DType::F32));

        let zero_c = g.add_node(
            Op::Constant {
                data: 0.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let q_scaled = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![q_in, zero_c],
            Shape::new(&[1, s, nh * hd], DType::F32),
        );

        let mut qsa_attrs = Vec::with_capacity(36);
        for v in [
            s as u32,
            r as u32,
            nh_idx as u32,
            hd_idx as u32,
            rot_half as u32,
            k_sel as u32,
            max_blocks_past as u32,
            b_new_max as u32,
        ] {
            qsa_attrs.extend_from_slice(&v.to_le_bytes());
        }
        qsa_attrs.extend_from_slice(&eps.to_le_bytes());
        let qsa_out = g.add_node(
            Op::Custom {
                name: OP_QWEN4_QSA_APPEND_AND_SELECT.to_string(),
                num_inputs: 8,
                attrs: qsa_attrs,
            },
            vec![pooled_in, tail_in, q3_in, k_raw_in, k_gain_p, cos_b_in, sin_b_in, ctrl_in],
            Shape::new(&[qsa_out_elems], DType::F32),
        );

        let sel_node = if has_qsa { qsa_out } else { ctrl_in };
        let mut attend_attrs = Vec::with_capacity(40);
        for v in [
            nh as u32,
            n_kv as u32,
            s as u32,
            hd as u32,
            if is_int8 { gs as u32 } else { 1u32 },
            if has_qsa { sel_stride as u32 } else { 1u32 },
            u32::from(has_qsa),
            u32::from(is_int8),
            max_cells as u32,
        ] {
            attend_attrs.extend_from_slice(&v.to_le_bytes());
        }
        attend_attrs.extend_from_slice(&scale.to_le_bytes());

        let attn_inputs = if is_int8 {
            let pk = g.input("past_kq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
            let pv = g.input("past_vq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
            let pks = g.input("past_ks", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
            let pvs = g.input("past_vs", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
            let mut qattrs = Vec::with_capacity(16);
            for v in [s as u32, n_kv as u32, hd as u32, gs as u32] {
                qattrs.extend_from_slice(&v.to_le_bytes());
            }
            let st_bytes = kv_q8_stage_bytes(s, n_kv, hd, gs);
            let st = g.add_node(
                Op::Custom {
                    name: OP_QWEN4_KV_Q8_QUANTIZE.to_string(),
                    num_inputs: 2,
                    attrs: qattrs,
                },
                vec![k_cur, v_cur],
                Shape::new(&[st_bytes], DType::U8),
            );
            vec![q_scaled, pk, pv, pks, pvs, st, sel_node, ctrl_in]
        } else {
            let pk = g.input("past_k", Shape::new(&[1, cap, n_kv * hd], DType::F32));
            let pv = g.input("past_v", Shape::new(&[1, cap, n_kv * hd], DType::F32));
            vec![q_scaled, pk, pv, k_cur, v_cur, q_scaled, sel_node, ctrl_in]
        };

        let y = g.add_node(
            Op::Custom {
                name: OP_QWEN4_KV_Q8_ATTEND.to_string(),
                num_inputs: 8,
                attrs: attend_attrs,
            },
            attn_inputs,
            Shape::new(&[1, s, nh * hd], DType::F32),
        );
        g.set_outputs(vec![y]);

        let k_gain_v: Vec<f32> = (0..hd_idx).map(|i| 0.8 + ((i % 13) as f32) * 0.05).collect();
        let q_v: Vec<f32> = (0..s * nh * hd).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
        let k_cur_v: Vec<f32> = (0..s * n_kv * hd).map(|i| ((i as f32) * 0.023 + 0.3).cos() * 0.5).collect();
        let v_cur_v: Vec<f32> = (0..s * n_kv * hd).map(|i| ((i as f32) * 0.019 - 0.2).sin() * 0.5).collect();
        let past_k_f32: Vec<f32> = (0..cap * n_kv * hd).map(|i| ((i as f32) * 0.011 + 0.1).sin() * 0.4).collect();
        let past_v_f32: Vec<f32> = (0..cap * n_kv * hd).map(|i| ((i as f32) * 0.015 - 0.4).cos() * 0.4).collect();
        let pooled_v: Vec<f32> = (0..max_blocks_past * hd_idx).map(|i| ((i as f32) * 0.029).sin() * 0.6).collect();
        let tail_v: Vec<f32> = (0..(r - 1) * hd_idx).map(|i| ((i as f32) * 0.037).cos() * 0.5).collect();
        let q3_v: Vec<f32> = (0..s * nh_idx * hd_idx).map(|i| ((i as f32) * 0.041).sin() * 0.7 + 0.2).collect();
        let k_raw_v: Vec<f32> = (0..s * hd_idx).map(|i| ((i as f32) * 0.053).cos() * 0.5).collect();
        let cos_b_v: Vec<f32> = (0..b_new_max * rope_half).map(|i| ((i as f32) * 0.07).cos()).collect();
        let sin_b_v: Vec<f32> = (0..b_new_max * rope_half).map(|i| ((i as f32) * 0.07).sin()).collect();
        let ctrl_v = [pos_0 as f32, real_len as f32, 0.0, 0.0];

        let (past_kq, past_vq, past_ks, past_vs, _) = cpu_quantize_q8(&past_k_f32, &past_v_f32, cap, n_kv, hd, gs);
        let (new_kq, new_vq, new_ks, new_vs, _) = cpu_quantize_q8(&k_cur_v, &v_cur_v, s, n_kv, hd, gs);
        let (exp_sel, _) = cpu_pool_and_select(
            &pooled_v, &tail_v, &q3_v, &k_raw_v, &k_gain_v, &cos_b_v, &sin_b_v,
            pos_0, real_len, s, r, nh_idx, hd_idx, rot_half, rope_half, k_sel,
            max_blocks_past, b_new_max, sel_stride, eps,
        );
        let exp_y = cpu_kv_attend(
            &q_v, &past_k_f32, &past_v_f32, &k_cur_v, &v_cur_v,
            &past_kq, &past_vq, &past_ks, &past_vs,
            &new_kq, &new_vq, &new_ks, &new_vs,
            &exp_sel, pos_0, real_len, nh, n_kv, s, hd, gs, sel_stride, has_qsa, is_int8, scale,
        );

        let mut exe = Session::new(Device::Metal).compile(g);
        exe.set_param("k_gain", &k_gain_v);
        exe.finalize_params();

        let past_kq_f32: Vec<f32> = past_kq.iter().map(|&b| b as f32).collect();
        let past_vq_f32: Vec<f32> = past_vq.iter().map(|&b| b as f32).collect();
        let past_ks_bytes: Vec<f32> = past_ks.iter().flat_map(|u| u.to_le_bytes()).map(|b| b as f32).collect();
        let past_vs_bytes: Vec<f32> = past_vs.iter().flat_map(|u| u.to_le_bytes()).map(|b| b as f32).collect();

        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("q", q_v.as_slice()),
            ("k_cur", k_cur_v.as_slice()),
            ("v_cur", v_cur_v.as_slice()),
            ("ctrl", ctrl_v.as_slice()),
            ("idx_pooled", pooled_v.as_slice()),
            ("idx_tail", tail_v.as_slice()),
            ("q3", q3_v.as_slice()),
            ("k_raw", k_raw_v.as_slice()),
            ("cos_b", cos_b_v.as_slice()),
            ("sin_b", sin_b_v.as_slice()),
        ];
        if is_int8 {
            inputs.extend_from_slice(&[
                ("past_kq", past_kq_f32.as_slice()),
                ("past_vq", past_vq_f32.as_slice()),
                ("past_ks", past_ks_bytes.as_slice()),
                ("past_vs", past_vs_bytes.as_slice()),
            ]);
        } else {
            inputs.extend_from_slice(&[
                ("past_k", past_k_f32.as_slice()),
                ("past_v", past_v_f32.as_slice()),
            ]);
        }
        let outs = exe.run(&inputs);
        let got_y = &outs[0];
        let max_err: f32 = got_y.iter().zip(exp_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let tol = if is_int8 { 1e-3 } else { 1e-4 };
        assert!(
            max_err < tol,
            "hd256 gqa4 parity mismatch (s={s}, has_qsa={has_qsa}, is_int8={is_int8}, icb={icb_flag}): max_err={max_err} >= {tol}"
        );
    }
}

#[test]
fn qwen4_qsa_kv_long_ctx_32k_icb_parity() {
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
    let cap = 32_768usize;
    let s = 8usize;
    let pos_0 = 28_000usize;
    let real_len = 6usize;
    let nh = 16usize;
    let n_kv = 2usize;
    let hd = 256usize;
    let gs = 64usize;
    let groups = hd / gs;
    let r = 4usize;
    let k_sel = 64usize;
    let nh_idx = 2usize;
    let hd_idx = 64usize;
    let rot_half = 16usize;
    let rope_half = 32usize;
    let max_blocks_past = cap / r;
    let b_new_max = (s + r - 1) / r + 1;
    let max_sel = k_sel * r + r.saturating_sub(1);
    let sel_stride = (1 + max_sel).div_ceil(4) * 4;
    let qsa_out_elems = s * sel_stride + b_new_max * hd_idx;
    let max_cells = max_sel;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let mut g = Graph::new("qwen4_qsa_kv_long_ctx_32k");
    let q_in = g.input("q", Shape::new(&[1, s, nh * hd], DType::F32));
    let k_cur = g.input("k_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
    let v_cur = g.input("v_cur", Shape::new(&[1, s, n_kv * hd], DType::F32));
    let ctrl_in = g.input("ctrl", Shape::new(&[4], DType::F32));
    let pooled_in = g.input("idx_pooled", Shape::new(&[1, max_blocks_past, hd_idx], DType::F32));
    let tail_in = g.input("idx_tail", Shape::new(&[1, r - 1, hd_idx], DType::F32));
    let q3_in = g.input("q3", Shape::new(&[s, nh_idx, hd_idx], DType::F32));
    let k_raw_in = g.input("k_raw", Shape::new(&[s, hd_idx], DType::F32));
    let k_gain_p = g.param("k_gain", Shape::new(&[hd_idx], DType::F32));
    let cos_b_in = g.input("cos_b", Shape::new(&[b_new_max, rope_half], DType::F32));
    let sin_b_in = g.input("sin_b", Shape::new(&[b_new_max, rope_half], DType::F32));
    let pk = g.input("past_kq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
    let pv = g.input("past_vq", Shape::new(&[1, cap, n_kv * hd], DType::I8));
    let pks = g.input("past_ks", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));
    let pvs = g.input("past_vs", Shape::new(&[1, cap, n_kv * groups * 2], DType::U8));

    let mut qsa_attrs = Vec::with_capacity(36);
    for v in [
        s as u32,
        r as u32,
        nh_idx as u32,
        hd_idx as u32,
        rot_half as u32,
        k_sel as u32,
        max_blocks_past as u32,
        b_new_max as u32,
    ] {
        qsa_attrs.extend_from_slice(&v.to_le_bytes());
    }
    qsa_attrs.extend_from_slice(&eps.to_le_bytes());
    let qsa_out = g.add_node(
        Op::Custom {
            name: OP_QWEN4_QSA_APPEND_AND_SELECT.to_string(),
            num_inputs: 8,
            attrs: qsa_attrs,
        },
        vec![pooled_in, tail_in, q3_in, k_raw_in, k_gain_p, cos_b_in, sin_b_in, ctrl_in],
        Shape::new(&[qsa_out_elems], DType::F32),
    );

    let mut qattrs = Vec::with_capacity(16);
    for v in [s as u32, n_kv as u32, hd as u32, gs as u32] {
        qattrs.extend_from_slice(&v.to_le_bytes());
    }
    let st_bytes = kv_q8_stage_bytes(s, n_kv, hd, gs);
    let st = g.add_node(
        Op::Custom {
            name: OP_QWEN4_KV_Q8_QUANTIZE.to_string(),
            num_inputs: 2,
            attrs: qattrs,
        },
        vec![k_cur, v_cur],
        Shape::new(&[st_bytes], DType::U8),
    );

    let mut attend_attrs = Vec::with_capacity(40);
    for v in [
        nh as u32,
        n_kv as u32,
        s as u32,
        hd as u32,
        gs as u32,
        sel_stride as u32,
        1u32,
        1u32,
        max_cells as u32,
    ] {
        attend_attrs.extend_from_slice(&v.to_le_bytes());
    }
    attend_attrs.extend_from_slice(&scale.to_le_bytes());
    let y = g.add_node(
        Op::Custom {
            name: OP_QWEN4_KV_Q8_ATTEND.to_string(),
            num_inputs: 8,
            attrs: attend_attrs,
        },
        vec![q_in, pk, pv, pks, pvs, st, qsa_out, ctrl_in],
        Shape::new(&[1, s, nh * hd], DType::F32),
    );
    g.set_outputs(vec![y]);

    let k_gain_v: Vec<f32> = (0..hd_idx).map(|i| 0.8 + ((i % 13) as f32) * 0.05).collect();
    let q_v: Vec<f32> = (0..s * nh * hd).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
    let k_cur_v: Vec<f32> = (0..s * n_kv * hd).map(|i| ((i as f32) * 0.023 + 0.3).cos() * 0.5).collect();
    let v_cur_v: Vec<f32> = (0..s * n_kv * hd).map(|i| ((i as f32) * 0.019 - 0.2).sin() * 0.5).collect();
    let pooled_v: Vec<f32> = (0..max_blocks_past * hd_idx).map(|i| ((i as f32) * 0.029).sin() * 0.6).collect();
    let tail_v: Vec<f32> = (0..(r - 1) * hd_idx).map(|i| ((i as f32) * 0.037).cos() * 0.5).collect();
    let q3_v: Vec<f32> = (0..s * nh_idx * hd_idx).map(|i| ((i as f32) * 0.041).sin() * 0.7 + 0.2).collect();
    let k_raw_v: Vec<f32> = (0..s * hd_idx).map(|i| ((i as f32) * 0.053).cos() * 0.5).collect();
    let cos_b_v: Vec<f32> = (0..b_new_max * rope_half).map(|i| ((i as f32) * 0.07).cos()).collect();
    let sin_b_v: Vec<f32> = (0..b_new_max * rope_half).map(|i| ((i as f32) * 0.07).sin()).collect();
    let ctrl_v = [pos_0 as f32, real_len as f32, 0.0, 0.0];

    let past_kq: Vec<i8> = (0..cap * n_kv * hd)
        .map(|i| (((i * 17 + 11) % 251) as i32 - 125) as i8)
        .collect();
    let past_vq: Vec<i8> = (0..cap * n_kv * hd)
        .map(|i| (((i * 23 + 7) % 251) as i32 - 125) as i8)
        .collect();
    let scale_bits = half::f16::from_f32(0.004).to_bits();
    let past_ks: Vec<u16> = vec![scale_bits; cap * n_kv * groups];
    let past_vs: Vec<u16> = vec![scale_bits; cap * n_kv * groups];
    let (new_kq, new_vq, new_ks, new_vs, _) = cpu_quantize_q8(&k_cur_v, &v_cur_v, s, n_kv, hd, gs);
    let (exp_sel, _) = cpu_pool_and_select(
        &pooled_v, &tail_v, &q3_v, &k_raw_v, &k_gain_v, &cos_b_v, &sin_b_v,
        pos_0, real_len, s, r, nh_idx, hd_idx, rot_half, rope_half, k_sel,
        max_blocks_past, b_new_max, sel_stride, eps,
    );
    let exp_y = cpu_kv_attend(
        &q_v, &[], &[], &k_cur_v, &v_cur_v,
        &past_kq, &past_vq, &past_ks, &past_vs,
        &new_kq, &new_vq, &new_ks, &new_vs,
        &exp_sel, pos_0, real_len, nh, n_kv, s, hd, gs, sel_stride, true, true, scale,
    );

    let mut exe = Session::new(Device::Metal).compile(g);
    exe.set_param("k_gain", &k_gain_v);
    exe.finalize_params();

    let past_kq_f32: Vec<f32> = past_kq.iter().map(|&b| b as f32).collect();
    let past_vq_f32: Vec<f32> = past_vq.iter().map(|&b| b as f32).collect();
    let past_ks_bytes: Vec<f32> = past_ks
        .iter()
        .flat_map(|u| u.to_le_bytes())
        .map(|b| b as f32)
        .collect();
    let past_vs_bytes: Vec<f32> = past_vs
        .iter()
        .flat_map(|u| u.to_le_bytes())
        .map(|b| b as f32)
        .collect();
    let outs = exe.run(&[
        ("q", q_v.as_slice()),
        ("k_cur", k_cur_v.as_slice()),
        ("v_cur", v_cur_v.as_slice()),
        ("ctrl", ctrl_v.as_slice()),
        ("idx_pooled", pooled_v.as_slice()),
        ("idx_tail", tail_v.as_slice()),
        ("q3", q3_v.as_slice()),
        ("k_raw", k_raw_v.as_slice()),
        ("cos_b", cos_b_v.as_slice()),
        ("sin_b", sin_b_v.as_slice()),
        ("past_kq", past_kq_f32.as_slice()),
        ("past_vq", past_vq_f32.as_slice()),
        ("past_ks", past_ks_bytes.as_slice()),
        ("past_vs", past_vs_bytes.as_slice()),
    ]);
    let got_y = &outs[0];
    let max_err: f32 = got_y
        .iter()
        .zip(exp_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        max_err < 1e-3,
        "32K QSA+Int8 KV Metal ICB parity mismatch: max_err={max_err} >= 1e-3"
    );
}
