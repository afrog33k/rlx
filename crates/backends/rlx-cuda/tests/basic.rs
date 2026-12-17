// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Basic tests for the CUDA backend.
//!
//! Every test starts with `if !rlx_cuda::is_available() { return; }` —
//! the crate compiles fine on Mac (and any other CUDA-less host) via
//! cudarc's dynamic-loading, so unit-test runs on those machines just
//! no-op. On a real CUDA box the same tests dispatch and assert on
//! actual GPU output.

use rlx_cuda::backend::CudaExecutable;
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, GraphExt, Shape};

const QK_K: usize = 256;

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn close_rel(a: &[f32], b: &[f32], abs_tol: f32, rel_tol: f32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= abs_tol.max(rel_tol * y.abs()))
}

#[test]
fn binary_add_matches_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let mut g = Graph::new("add");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.input("y", Shape::new(&[4], DType::F32));
    let z = g.binary(BinaryOp::Add, x, y, Shape::new(&[4], DType::F32));
    g.set_outputs(vec![z]);
    let mut exe = CudaExecutable::compile(g);
    let out = exe.run(&[
        ("x", &[1.0_f32, 2.0, 3.0, 4.0]),
        ("y", &[10.0_f32, 20.0, 30.0, 40.0]),
    ]);
    assert_eq!(out[0], vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn relu_clamps_negatives_to_zero() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let mut g = Graph::new("relu");
    let x = g.input("x", Shape::new(&[5], DType::F32));
    let y = g.activation(Activation::Relu, x, Shape::new(&[5], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    let out = exe.run(&[("x", &[-2.0_f32, -0.5, 0.0, 1.0, 3.0])]);
    assert_eq!(out[0], vec![0.0, 0.0, 0.0, 1.0, 3.0]);
}

#[test]
fn matmul_2x3x2_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let mut g = Graph::new("mm");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32));
    let y = g.matmul(x, w, Shape::new(&[2, 2], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param("w", &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    let xv = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let outs = exe.run(&[("x", &xv)]);
    // Reference: row-major matmul.
    let mut want = vec![0.0_f32; 4];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..3 {
                want[i * 2 + j] += xv[i * 3 + k] * [0.1, 0.2, 0.3, 0.4, 0.5, 0.6][k * 2 + j];
            }
        }
    }
    assert!(
        close(&outs[0], &want, 1e-4),
        "matmul mismatch: got {:?} want {want:?}",
        outs[0]
    );
}

#[test]
fn gated_delta_net_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    use rlx_ir::Op;

    let (b, s, h, n) = (1, 4, 2, 3);
    let mut g = Graph::new("gdn");
    let bshn = Shape::new(&[b, s, h, n], DType::F32);
    let bsh = Shape::new(&[b, s, h], DType::F32);
    let q = g.input("q", bshn.clone());
    let k = g.input("k", bshn.clone());
    let v = g.input("v", bshn.clone());
    let g_in = g.input("g", bsh.clone());
    let beta = g.input("beta", bsh);
    let y = g.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state: false,
            gate_per_channel: false,
        },
        vec![q, k, v, g_in, beta],
        bshn,
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);

    let nqkv = b * s * h * n;
    let ngb = b * s * h;
    let q_data: Vec<f32> = (0..nqkv).map(|i| 0.05 + 0.03 * (i as f32)).collect();
    let k_data: Vec<f32> = (0..nqkv).map(|i| 0.10 + 0.02 * (i as f32)).collect();
    let v_data: Vec<f32> = (0..nqkv).map(|i| 0.30 + 0.05 * (i as f32)).collect();
    let g_data: Vec<f32> = (0..ngb).map(|i| -0.20 - 0.01 * (i as f32)).collect();
    let beta_data: Vec<f32> = (0..ngb).map(|i| 0.40 + 0.02 * (i as f32)).collect();

    let r = exe.run(&[
        ("q", &q_data),
        ("k", &k_data),
        ("v", &v_data),
        ("g", &g_data),
        ("beta", &beta_data),
    ]);

    let scale = 1.0f32 / (n as f32).sqrt();
    let mut want = vec![0f32; nqkv];
    let mut state = vec![0f32; h * n * n];
    let mut sk = vec![0f32; n];

    for bi in 0..b {
        for st in state.iter_mut() {
            *st = 0.0;
        }
        for ti in 0..s {
            let step_qkv = bi * s * h * n + ti * h * n;
            let step_gb = bi * s * h + ti * h;
            for hi in 0..h {
                let q_row = &q_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let k_row = &k_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let v_row = &v_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let g_t = g_data[step_gb + hi];
                let beta_t = beta_data[step_gb + hi];

                let s_base = hi * n * n;
                let s_mat = &mut state[s_base..s_base + n * n];

                let g_exp = g_t.exp();
                for v in s_mat.iter_mut() {
                    *v *= g_exp;
                }
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..n {
                        acc += s_mat[i * n + j] * k_row[i];
                    }
                    sk[j] = acc;
                }
                for j in 0..n {
                    sk[j] = (v_row[j] - sk[j]) * beta_t;
                }
                for i in 0..n {
                    for j in 0..n {
                        s_mat[i * n + j] += k_row[i] * sk[j];
                    }
                }
                let out_row = &mut want[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..n {
                        acc += s_mat[i * n + j] * q_row[i];
                    }
                    out_row[j] = acc * scale;
                }
            }
        }
    }
    assert!(
        close(&r[0], &want, 1e-4),
        "GatedDeltaNet mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn gated_delta_net_carry_exports_final_state() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    use rlx_ir::Op;

    let (b, s, h, n) = (1, 4, 2, 3);
    let mut g = Graph::new("gdn_carry_export");
    let bshn = Shape::new(&[b, s, h, n], DType::F32);
    let bsh = Shape::new(&[b, s, h], DType::F32);
    let state_shape = Shape::new(&[b, h, n, n], DType::F32);
    let q = g.input("q", bshn.clone());
    let k = g.input("k", bshn.clone());
    let v = g.input("v", bshn.clone());
    let g_in = g.input("g", bsh.clone());
    let beta = g.input("beta", bsh);
    let state = g.input("state", state_shape.clone());
    let y = g.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state: true,
            gate_per_channel: false,
        },
        vec![q, k, v, g_in, beta, state],
        bshn,
    );
    // Same materialize pattern as qwen35 prefill-cache export.
    let scan_sum = g.sum(y, vec![0, 1, 2, 3], false);
    let one = g.add_node(
        Op::Constant {
            data: 1.0f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let zero = g.add_node(
        Op::Constant {
            data: 0.0f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let zero_dep = g.mul(scan_sum, zero);
    let scale = g.add(one, zero_dep);
    let state_out = g.mul(state, scale);
    g.set_outputs(vec![y, state_out]);
    let mut exe = CudaExecutable::compile(g);

    let nqkv = b * s * h * n;
    let ngb = b * s * h;
    let nstate = b * h * n * n;
    let q_data: Vec<f32> = (0..nqkv).map(|i| 0.05 + 0.03 * (i as f32)).collect();
    let k_data: Vec<f32> = (0..nqkv).map(|i| 0.10 + 0.02 * (i as f32)).collect();
    let v_data: Vec<f32> = (0..nqkv).map(|i| 0.30 + 0.05 * (i as f32)).collect();
    let g_data: Vec<f32> = (0..ngb).map(|i| -0.20 - 0.01 * (i as f32)).collect();
    let beta_data: Vec<f32> = (0..ngb).map(|i| 0.40 + 0.02 * (i as f32)).collect();
    let state0 = vec![0f32; nstate];

    let r = exe.run(&[
        ("q", &q_data),
        ("k", &k_data),
        ("v", &v_data),
        ("g", &g_data),
        ("beta", &beta_data),
        ("state", &state0),
    ]);
    let nnz = r[1].iter().filter(|&&x| x != 0.0).count();
    eprintln!(
        "gdn carry export: state nnz={nnz}/{nstate} max={}",
        r[1].iter().cloned().fold(0.0f32, f32::max)
    );
    assert!(
        nnz > 0,
        "GatedDeltaNet carry must leave non-zero final state; got all zeros"
    );
}

#[test]
fn dequant_matmul_gguf_q8k_matches_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let k = 256;
    let n = 1;
    let m = 2;
    let scale = 0.0625f32;
    let qs: [i8; QK_K] = std::array::from_fn(|i| (i as i32 - 128) as i8);
    let mut packed = Vec::new();
    packed.extend_from_slice(&scale.to_le_bytes());
    for &q in &qs {
        packed.push(q as u8);
    }
    for _ in 0..(QK_K / 16) {
        packed.extend_from_slice(&0i16.to_le_bytes());
    }
    let x: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.001 - 0.5).collect();
    let mut expected = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0f32;
            for kk in 0..k {
                acc += x[r * k + kk] * (scale * qs[kk] as f32);
            }
            expected[r * n + c] = acc;
        }
    }

    let mut g = Graph::new("dq_gguf_q8k");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8K,
        },
        vec![x_in, w_param],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param_bytes("w_q", &packed);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close(&out[0], &expected, 1e-3),
        "GGUF Q8K DequantMatMul mismatch: got {:?} want {expected:?}",
        out[0]
    );
}

#[test]
fn layer_norm2d_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let n = 1usize;
    let c = 4usize;
    let h = 3usize;
    let w = 3usize;
    let x: Vec<f32> = (0..n * c * h * w)
        .map(|i| (i as f32) * 0.01 - 0.1)
        .collect();
    let gamma: Vec<f32> = (0..c).map(|i| 1.0 + 0.05 * i as f32).collect();
    let beta: Vec<f32> = (0..c).map(|i| -0.02 * i as f32).collect();
    let mut want = vec![0f32; x.len()];
    rlx_cpu::kernels::layer_norm2d_nchw(&x, &gamma, &beta, &mut want, n, c, h, w, 1e-5);

    let mut g = Graph::new("ln2d");
    let x_in = g.input("x", Shape::new(&[n, c, h, w], DType::F32));
    let g_p = g.param("gamma", Shape::new(&[c], DType::F32));
    let b_p = g.param("beta", Shape::new(&[c], DType::F32));
    let y = g.layer_norm2d(x_in, g_p, b_p, 1e-5);
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param("gamma", &gamma);
    exe.set_param("beta", &beta);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close(&out[0], &want, 1e-4),
        "LayerNorm2d mismatch: max |Δ| = {:.3e}",
        out[0]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    );
}

#[test]
fn conv_transpose2d_stride2_k2_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let n = 1usize;
    let c_in = 2usize;
    let h = 4usize;
    let w_in = 4usize;
    let c_out = 3usize;
    let kh = 2usize;
    let kw = 2usize;
    let sh = 2usize;
    let sw = 2usize;
    let ph = 0usize;
    let pw = 0usize;
    let dh = 1usize;
    let dw = 1usize;
    let groups = 1usize;
    let h_out = (h - 1) * sh - 2 * ph + dh * (kh - 1) + 1;
    let w_out = (w_in - 1) * sw - 2 * pw + dw * (kw - 1) + 1;
    let x: Vec<f32> = (0..n * c_in * h * w_in)
        .map(|i| (i as f32) * 0.02 - 0.2)
        .collect();
    let weight: Vec<f32> = (0..c_in * c_out * kh * kw)
        .map(|i| 0.1 + 0.01 * (i as f32))
        .collect();
    let mut want = vec![0f32; n * c_out * h_out * w_out];
    rlx_cpu::kernels::conv_transpose2d_nchw(
        &x, &weight, &mut want, n, c_in, h, w_in, c_out, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
        dw, groups,
    );

    let mut g = Graph::new("conv_t2d");
    let x_in = g.input("x", Shape::new(&[n, c_in, h, w_in], DType::F32));
    let w_p = g.param("w", Shape::new(&[c_in, c_out, kh, kw], DType::F32));
    let y = g.conv_transpose2d(
        x_in,
        w_p,
        [kh, kw],
        [sh, sw],
        [ph, pw],
        [dh, dw],
        [0, 0],
        groups,
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param("w", &weight);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close(&out[0], &want, 1e-4),
        "ConvTranspose2d mismatch: max |Δ| = {:.3e}",
        out[0]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    );
}

#[test]
fn group_norm_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let n = 1usize;
    let c = 8usize;
    let h = 4usize;
    let w = 4usize;
    let num_groups = 2usize;
    let x: Vec<f32> = (0..n * c * h * w)
        .map(|i| (i as f32) * 0.01 - 0.2)
        .collect();
    let gamma: Vec<f32> = (0..c).map(|i| 1.0 + 0.02 * i as f32).collect();
    let beta: Vec<f32> = (0..c).map(|i| -0.01 * i as f32).collect();
    let mut want = vec![0f32; x.len()];
    rlx_cpu::kernels::group_norm_nchw(&x, &gamma, &beta, &mut want, n, c, h, w, num_groups, 1e-5);

    let mut g = Graph::new("gn");
    let x_in = g.input("x", Shape::new(&[n, c, h, w], DType::F32));
    let g_p = g.param("gamma", Shape::new(&[c], DType::F32));
    let b_p = g.param("beta", Shape::new(&[c], DType::F32));
    let y = g.group_norm(x_in, g_p, b_p, num_groups, 1e-5);
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param("gamma", &gamma);
    exe.set_param("beta", &beta);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close(&out[0], &want, 1e-4),
        "GroupNorm mismatch: max |Δ| = {:.3e}",
        out[0]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    );
}

#[test]
fn resize_nearest_2x_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let n = 1usize;
    let c = 3usize;
    let h = 5usize;
    let w = 7usize;
    let x: Vec<f32> = (0..n * c * h * w).map(|i| (i as f32) * 0.003).collect();
    let mut want = vec![0f32; n * c * h * 2 * w * 2];
    rlx_cpu::kernels::resize_nearest_2x_nchw(&x, &mut want, c, h, w);

    let mut g = Graph::new("up2");
    let x_in = g.input("x", Shape::new(&[n, c, h, w], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::ResizeNearest2x,
        vec![x_in],
        Shape::new(&[n, c, h * 2, w * 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close(&out[0], &want, 1e-6),
        "ResizeNearest2x mismatch: max |Δ| = {:.3e}",
        out[0]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    );
}

#[test]
fn attention_bshd_eeg_shape_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    use rlx_ir::op::MaskKind;

    let (b, s, nh, dh) = (1, 191, 8, 25);
    let n = b * s * nh * dh;
    let q: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let k: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos() * 0.3).collect();
    let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) % 1.0 - 0.5).collect();

    let want = rlx_ir::cpu_attention_bshd(&q, &k, &v, b, s, nh, dh);

    let mut g = Graph::new("bshd_eeg");
    let qi = g.input("q", Shape::new(&[b, s, nh, dh], DType::F32));
    let ki = g.input("k", Shape::new(&[b, s, nh, dh], DType::F32));
    let vi = g.input("v", Shape::new(&[b, s, nh, dh], DType::F32));
    let o = g.add_node(
        rlx_ir::Op::Attention {
            num_heads: nh,
            head_dim: dh,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![qi, ki, vi],
        Shape::new(&[b, s, nh, dh], DType::F32),
    );
    g.set_outputs(vec![o]);
    let mut exe = CudaExecutable::compile(g);
    let got = exe
        .run(&[("q", &q), ("k", &k), ("v", &v)])
        .into_iter()
        .next()
        .unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-3,
        "BSHD flash attention [1,191,8,25] max_abs={err:.3e}",
    );
}

#[test]
fn attention_bshd_head_dim_256_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    use rlx_ir::op::MaskKind;

    // Gemma 3 270M geometry (row kernel path: head_dim > 128).
    let (b, s, nh, dh) = (1, 21, 4, 256);
    let n = b * s * nh * dh;
    let q: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let k: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos() * 0.3).collect();
    let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) % 1.0 - 0.5).collect();

    let want = rlx_ir::cpu_attention_bshd(&q, &k, &v, b, s, nh, dh);

    let mut g = Graph::new("bshd_gemma3");
    let qi = g.input("q", Shape::new(&[b, s, nh, dh], DType::F32));
    let ki = g.input("k", Shape::new(&[b, s, nh, dh], DType::F32));
    let vi = g.input("v", Shape::new(&[b, s, nh, dh], DType::F32));
    let o = g.add_node(
        rlx_ir::Op::Attention {
            num_heads: nh,
            head_dim: dh,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![qi, ki, vi],
        Shape::new(&[b, s, nh, dh], DType::F32),
    );
    g.set_outputs(vec![o]);
    let mut exe = CudaExecutable::compile(g);
    let got = exe
        .run(&[("q", &q), ("k", &k), ("v", &v)])
        .into_iter()
        .next()
        .unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-3,
        "BSHD row attention [1,21,4,256] max_abs={err:.3e}",
    );
}

#[test]
fn packed_bshd_attn_matches_cpu_ref() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    use rlx_ir::op::{MaskKind, Op};

    let (b, s, nh, dh) = (1, 191, 8, 25);
    let hd = nh * dh;
    let f = DType::F32;
    let n = b * s * hd;
    let x_v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin()).collect();
    let w_v: Vec<f32> = (0..(hd * 3 * hd))
        .map(|i| (i as f32 * 0.01).cos() * 0.1)
        .collect();
    let b_v: Vec<f32> = (0..(3 * hd)).map(|i| i as f32 * 0.001).collect();

    let mut g_pack = Graph::new("pack");
    let x = g_pack.input("x", Shape::new(&[b, s, hd], f));
    let w = g_pack.param("w", Shape::new(&[hd, 3 * hd], f));
    let bias = g_pack.param("b", Shape::new(&[3 * hd], f));
    let qkv = g_pack.add_node(
        Op::FusedMatMulBiasAct { activation: None },
        vec![x, w, bias],
        Shape::new(&[b, s, 3 * hd], f),
    );
    let qkv4 = g_pack.reshape_(qkv, vec![b as i64, s as i64, 3, nh as i64, dh as i64]);
    g_pack.set_outputs(vec![qkv4]);

    let mut pack_exe = CudaExecutable::compile(g_pack);
    pack_exe.set_param("w", &w_v);
    pack_exe.set_param("b", &b_v);
    let packed = pack_exe.run(&[("x", &x_v)]).into_iter().next().unwrap();
    let want = rlx_ir::cpu_attention_packed_bshd_qkv(&packed, b, s, nh, dh);

    let mut g_attn = Graph::new("attn_pack");
    let pin = g_attn.input("p", Shape::new(&[b, s, 3, nh, dh], f));
    let q0 = g_attn.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: 1,
        },
        vec![pin],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let k0 = g_attn.add_node(
        Op::Narrow {
            axis: 2,
            start: 1,
            len: 1,
        },
        vec![pin],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let v0 = g_attn.add_node(
        Op::Narrow {
            axis: 2,
            start: 2,
            len: 1,
        },
        vec![pin],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let q = g_attn.reshape_(q0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    let k = g_attn.reshape_(k0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    let v = g_attn.reshape_(v0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    let out = g_attn.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: dh,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![q, k, v],
        Shape::new(&[b, s, nh, dh], f),
    );
    g_attn.set_outputs(vec![out]);
    let mut attn_exe = CudaExecutable::compile(g_attn);
    let got = attn_exe.run(&[("p", &packed)]).into_iter().next().unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-3,
        "packed BSHD flash attn max_abs={err:.3e} idx26862 want={} got={}",
        want[26862],
        got[26862]
    );
}

#[test]
fn run_slots_matches_run_single_output() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let mut g = Graph::new("slots");
    let x = g.input("x", Shape::new(&[1, 4], DType::F32));
    let w = g.param("w", Shape::new(&[4, 4], DType::F32));
    let y = g.matmul(x, w, Shape::new(&[1, 4], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param(
        "w",
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    let xv = [[1.0_f32, 2.0, 3.0, 4.0]];
    let via_run = exe.run(&[("x", &xv[0])])[0].clone();
    let slots = exe.run_slots(&[&xv[0]]).to_vec();
    assert_eq!(slots.len(), 1);
    let (byte_off, len) = slots[0];
    assert!(!exe.arena_ptr().is_null());
    let ptr = unsafe { exe.arena_ptr().add(byte_off) as *const f32 };
    let got = unsafe { std::slice::from_raw_parts(ptr, len) };
    assert!(
        close(got, &via_run, 1e-5),
        "run_slots readback mismatch: {:?} vs {:?}",
        got,
        via_run
    );
}

#[test]
fn welch_peaks_gpu_matches_cpu_reference() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let batch = 8usize;
    let n_fft = 256usize;
    let n_segments = 2usize;
    let k = 16usize;
    let seg_batch = batch * n_segments;
    let row_len = n_fft * 2;
    let mut spectrum = vec![0f32; seg_batch * row_len];
    for i in 0..spectrum.len() {
        spectrum[i] = ((i as f32) * 0.013).sin() * 0.5 + 0.01 * (i as f32).cos();
    }

    let mut g = Graph::new("welch_peaks");
    let spec_in = g.input("spec", Shape::new(&[seg_batch, row_len], DType::F32));
    let peaks = g.welch_peaks(spec_in, k, n_segments);
    g.set_outputs(vec![peaks]);
    let mut exe = CudaExecutable::compile(g);
    let gpu_out = exe.run(&[("spec", &spectrum)]).remove(0);

    let mut ref_out = vec![0f32; batch * k * 2];
    rlx_ir::audio::welch_peaks_block_f32(&spectrum, batch, n_fft, n_segments, k, &mut ref_out);
    assert!(
        close(&gpu_out, &ref_out, 1e-4),
        "welch_peaks_gpu mismatch max={:.3e}",
        gpu_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    );
}

fn deterministic_iq4_xs_bytes(rows: usize, k: usize) -> Vec<u8> {
    let blocks = (rows * k) / 256;
    let mut out = Vec::with_capacity(blocks * 136);
    for b in 0..blocks {
        let d_bits: u16 = if b % 2 == 0 { 0x3800 } else { 0x3400 };
        out.extend_from_slice(&d_bits.to_le_bytes());
        let sh = ((b * 0x1234 + 0x55AA) & 0xFFFF) as u16;
        out.extend_from_slice(&sh.to_le_bytes());
        for s in 0..4u8 {
            out.push(((b as u8).wrapping_mul(37).wrapping_add(s * 53)) ^ 0xA5);
        }
        for q in 0..128u8 {
            out.push((b as u8).wrapping_mul(19).wrapping_add(q.wrapping_mul(7)));
        }
    }
    out
}

fn deterministic_q4_k_bytes(rows: usize, k: usize) -> Vec<u8> {
    let blocks = (rows * k) / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    for b in 0..blocks {
        let d_bits: u16 = 0x3800;
        let dmin_bits: u16 = 0x3400;
        out.extend_from_slice(&d_bits.to_le_bytes());
        out.extend_from_slice(&dmin_bits.to_le_bytes());
        for s in 0..12u8 {
            out.push(((b as u8).wrapping_mul(13).wrapping_add(s * 7)) & 0x3F);
        }
        for q in 0..128u8 {
            out.push((b as u8).wrapping_mul(29).wrapping_add(q.wrapping_mul(11)));
        }
    }
    out
}

#[test]
fn dequant_matmul_gguf_iq4_xs_m1_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let m = 1usize;
    let k = 512usize;
    let n = 16usize;
    let packed = deterministic_iq4_xs_bytes(n, k);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.031).sin() * 0.4)
        .collect();
    let mut expected = vec![0f32; m * n];
    rlx_cpu::gguf_matmul::gguf_matmul_bt(
        &x,
        &packed,
        &mut expected,
        m,
        k,
        n,
        QuantScheme::GgufIQ4XS,
    );

    let mut g = Graph::new("dq_gguf_iq4_xs_m1");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufIQ4XS,
        },
        vec![x_in, w_param],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param_bytes("w_q", &packed);
    let out = exe.run(&[("x", &x)]);
    assert!(
        close_rel(&out[0], &expected, 1e-3, 1e-5),
        "GGUF IQ4_XS m=1 mismatch: got {:?} want {expected:?}",
        out[0]
    );
}

#[test]
fn dequant_grouped_matmul_gguf_routed_iq4_xs_and_q4k_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let m = 8usize;
    let k = 512usize;
    let n = 16usize;
    let num_experts = 4usize;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.023).cos() * 0.35)
        .collect();
    let idx = vec![2.0f32, 0.0, 3.0, 1.0, 2.0, 3.0, 0.0, 1.0];

    for (scheme, packed, expert_bytes) in [
        (
            QuantScheme::GgufIQ4XS,
            deterministic_iq4_xs_bytes(num_experts * n, k),
            n * (k / 256) * 136,
        ),
        (
            QuantScheme::GgufQ4K,
            deterministic_q4_k_bytes(num_experts * n, k),
            n * (k / 256) * 144,
        ),
    ] {
        let mut expected = vec![0f32; m * n];
        for r in 0..m {
            let e = idx[r] as usize;
            let w_slice = &packed[e * expert_bytes..(e + 1) * expert_bytes];
            if scheme == QuantScheme::GgufQ4K {
                let bpr = k / 256;
                let mut fblk = [0f32; 256];
                for j in 0..n {
                    let mut sum = 0f32;
                    for b in 0..bpr {
                        let boff = (j * bpr + b) * 144;
                        rlx_gguf::dequant_q4_k_block(&w_slice[boff..boff + 144], &mut fblk);
                        for t in 0..256 {
                            sum += x[r * k + b * 256 + t] * fblk[t];
                        }
                    }
                    expected[r * n + j] = sum;
                }
            } else {
                rlx_cpu::gguf_matmul::gguf_matmul_bt(
                    &x[r * k..(r + 1) * k],
                    w_slice,
                    &mut expected[r * n..(r + 1) * n],
                    1,
                    k,
                    n,
                    scheme,
                );
            }
        }

        let mut g = Graph::new("routed_gguf");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
        let idx_in = g.input("idx", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            rlx_ir::Op::DequantGroupedMatMul { scheme },
            vec![x_in, w_param, idx_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);
        let mut exe = CudaExecutable::compile(g);
        exe.set_param_bytes("w_q", &packed);
        let out = exe.run(&[("x", &x), ("idx", &idx)]);
        assert!(
            close_rel(&out[0], &expected, 1e-3, 1e-5),
            "routed {scheme:?} mismatch: got {:?} want {expected:?}",
            out[0]
        );
    }
}

#[test]
fn llada2_group_limited_gate_gpu_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let rows = 4usize;
    let num_experts = 256usize;
    let n_group = 8u32;
    let topk_group = 4u32;
    let top_k = 8u32;
    let routed_scaling = 2.5f32;

    let mut sig = vec![0f32; rows * num_experts];
    let mut route = vec![0f32; rows * num_experts];
    for t in 0..rows {
        for e in 0..num_experts {
            let x = ((t * 257 + e * 13) as f32) * 0.017;
            sig[t * num_experts + e] = 1.0 / (1.0 + (-x.sin()).exp());
            route[t * num_experts + e] = if t == 1 && e % 16 == 0 {
                0.75
            } else {
                x.cos() + 0.05 * (e as f32 / num_experts as f32)
            };
        }
    }

    let mut attrs = Vec::new();
    attrs.extend_from_slice(&n_group.to_le_bytes());
    attrs.extend_from_slice(&topk_group.to_le_bytes());
    attrs.extend_from_slice(&top_k.to_le_bytes());
    attrs.extend_from_slice(&routed_scaling.to_le_bytes());
    attrs.extend_from_slice(&(num_experts as u32).to_le_bytes());

    let mut expected = vec![0f32; rows * (top_k as usize) * 2];
    rlx_cpu::llada2_gate::execute_gate_f32(&sig, &route, &mut expected, &attrs).unwrap();

    let mut g = Graph::new("llada2_gate_gpu");
    let sig_in = g.input("sig", Shape::new(&[rows, num_experts], DType::F32));
    let route_in = g.input("route", Shape::new(&[rows, num_experts], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::Custom {
            name: "llada2.group_limited_gate".into(),
            num_inputs: 2,
            attrs,
        },
        vec![sig_in, route_in],
        Shape::new(&[rows, (top_k as usize) * 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    let out = exe.run(&[("sig", &sig), ("route", &route)]);
    assert!(
        close(&out[0], &expected, 1e-5),
        "llada2 gate GPU mismatch: got {:?} want {expected:?}",
        out[0]
    );
}

#[test]
fn dequant_matmul_gguf_nvfp4_m1_and_routed_matches_cpu() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let m = 8usize;
    let k = 1152usize; // Exact Inkling-2 down_exps k (multiple of 64, not 256)
    let n = 16usize;
    let num_experts = 4usize;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.019).cos() * 0.35)
        .collect();
    let idx = vec![2.0f32, 0.0, 3.0, 1.0, 2.0, 3.0, 0.0, 1.0];

    let blocks = (num_experts * n * k) / 64;
    let mut packed = Vec::with_capacity(blocks * 36);
    for b in 0..blocks {
        for sb in 0..4 {
            packed.push(0x38 + ((b + sb) as u8 & 0x0F));
        }
        for j in 0..32 {
            let lo = ((b * 3 + j) & 0x0F) as u8;
            let hi = ((b * 5 + j + 1) & 0x0F) as u8;
            packed.push(lo | (hi << 4));
        }
    }

    let expert_bytes = n * (k / 64) * 36;
    let mut expected = vec![0f32; m * n];
    for r in 0..m {
        let e = idx[r] as usize;
        rlx_cpu::gguf_matmul::gguf_matmul_bt(
            &x[r * k..(r + 1) * k],
            &packed[e * expert_bytes..(e + 1) * expert_bytes],
            &mut expected[r * n..(r + 1) * n],
            1,
            k,
            n,
            QuantScheme::GgufNVFP4,
        );
    }

    // 1. Dense m == 1 fused GEMV
    let mut g_m1 = Graph::new("nvfp4_m1");
    let x_m1 = g_m1.input("x", Shape::new(&[1, k], DType::F32));
    let w_m1 = g_m1.param("w_q", Shape::new(&[expert_bytes], DType::U8));
    let y_m1 = g_m1.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufNVFP4,
        },
        vec![x_m1, w_m1],
        Shape::new(&[1, n], DType::F32),
    );
    g_m1.set_outputs(vec![y_m1]);
    let mut exe_m1 = CudaExecutable::compile(g_m1);
    exe_m1.set_param_bytes("w_q", &packed[2 * expert_bytes..3 * expert_bytes]);
    let out_m1 = exe_m1.run(&[("x", &x[..k])]);
    assert!(
        close_rel(&out_m1[0], &expected[..n], 1e-3, 1e-5),
        "nvfp4 m1 mismatch: got {:?} want {:?}",
        out_m1[0],
        &expected[..n]
    );

    // 2. Capture-safe routed MoE GEMV (m = 8)
    let mut g = Graph::new("nvfp4_routed");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
    let idx_in = g.input("idx", Shape::new(&[m], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufNVFP4,
        },
        vec![x_in, w_param, idx_in],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = CudaExecutable::compile(g);
    exe.set_param_bytes("w_q", &packed);
    let out = exe.run(&[("x", &x), ("idx", &idx)]);
    assert!(
        close_rel(&out[0], &expected, 1e-3, 1e-5),
        "nvfp4 routed mismatch: got {:?} want {expected:?}",
        out[0]
    );
}

#[test]
fn dequant_grouped_mma_matches_cpu_nvfp4_iq4xs_q8() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let m = 192usize;
    let k = 256usize;
    let n = 128usize;
    let num_experts = 2usize;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.4)
        .collect();
    let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % num_experts) as f32).collect();

    for scheme in [
        QuantScheme::GgufNVFP4,
        QuantScheme::GgufIQ4XS,
        QuantScheme::GgufQ8_0,
    ] {
        let block_elems = scheme.gguf_block_size() as usize;
        let block_bytes = scheme.gguf_block_bytes() as usize;
        let blocks = (num_experts * n * k) / block_elems;
        let mut packed = Vec::with_capacity(blocks * block_bytes);
        for b in 0..blocks {
            match scheme {
                QuantScheme::GgufNVFP4 => {
                    for sb in 0..4 {
                        packed.push(0x38 + ((b + sb) as u8 & 0x07));
                    }
                    for j in 0..32 {
                        let lo = ((b * 3 + j) & 0x0F) as u8;
                        let hi = ((b * 5 + j + 1) & 0x0F) as u8;
                        packed.push(lo | (hi << 4));
                    }
                }
                QuantScheme::GgufIQ4XS => {
                    // f16 d = 2^-10 = 0.0009765625 (0x1800)
                    packed.extend_from_slice(&0x1800u16.to_le_bytes());
                    packed.extend_from_slice(&(((b * 17) as u16) & 0x5555).to_le_bytes());
                    for s in 0..4 {
                        packed.push((((b + s * 3) & 0x0F) | (((b + s + 5) & 0x0F) << 4)) as u8);
                    }
                    for j in 0..128 {
                        let lo = ((b * 3 + j) & 0x0F) as u8;
                        let hi = ((b * 7 + j + 2) & 0x0F) as u8;
                        packed.push(lo | (hi << 4));
                    }
                }
                QuantScheme::GgufQ8_0 => {
                    // f16 d = 0.0625 (0x2C00)
                    packed.extend_from_slice(&0x2C00u16.to_le_bytes());
                    for j in 0..32 {
                        packed.push((((b * 11 + j * 7) % 100) as i32 - 50) as i8 as u8);
                    }
                }
                _ => unreachable!(),
            }
        }
        let expert_bytes = n * (k / block_elems) * block_bytes;
        let mut expected = vec![0f32; m * n];
        for r in 0..m {
            let e = idx[r] as usize;
            rlx_cpu::gguf_matmul::gguf_matmul_bt(
                &x[r * k..(r + 1) * k],
                &packed[e * expert_bytes..(e + 1) * expert_bytes],
                &mut expected[r * n..(r + 1) * n],
                1,
                k,
                n,
                scheme,
            );
        }

        let mut g = Graph::new("grouped_mma_test");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
        let idx_in = g.input("idx", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            rlx_ir::Op::DequantGroupedMatMul { scheme },
            vec![x_in, w_param, idx_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);
        let mut exe = CudaExecutable::compile(g);
        exe.set_param_bytes("w_q", &packed);
        let out = exe.run(&[("x", &x), ("idx", &idx)]);
        let (mut worst_i, mut worst_ratio) = (0usize, 0.0f32);
        for (i, (&g, &w)) in out[0].iter().zip(expected.iter()).enumerate() {
            let ratio = (g - w).abs() / 2e-2f32.max(1e-2 * w.abs());
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_i = i;
            }
        }
        assert!(
            close_rel(&out[0], &expected, 2e-2, 1e-2),
            "{scheme:?} grouped_mma mismatch: worst_i={worst_i} (r={}, c={}) got={} want={} ratio={worst_ratio}",
            worst_i / n,
            worst_i % n,
            out[0][worst_i],
            expected[worst_i]
        );
    }
}

#[test]
fn dequant_dense_mma_matches_cpu_nvfp4_iq4xs_q8() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let k = 256usize;
    let n = 128usize;
    for m in [7usize, 192usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        for scheme in [
            QuantScheme::GgufNVFP4,
            QuantScheme::GgufIQ4XS,
            QuantScheme::GgufQ8_0,
        ] {
            let block_elems = scheme.gguf_block_size() as usize;
            let block_bytes = scheme.gguf_block_bytes() as usize;
            let blocks = (n * k) / block_elems;
            let mut packed = Vec::with_capacity(blocks * block_bytes);
            for b in 0..blocks {
                match scheme {
                    QuantScheme::GgufNVFP4 => {
                        for sb in 0..4 {
                            packed.push(0x38 + ((b + sb) as u8 & 0x07));
                        }
                        for j in 0..32 {
                            let lo = ((b * 3 + j) & 0x0F) as u8;
                            let hi = ((b * 5 + j + 1) & 0x0F) as u8;
                            packed.push(lo | (hi << 4));
                        }
                    }
                    QuantScheme::GgufIQ4XS => {
                        packed.extend_from_slice(&0x1800u16.to_le_bytes());
                        packed.extend_from_slice(&(((b * 17) as u16) & 0x5555).to_le_bytes());
                        for s in 0..4 {
                            packed.push((((b + s * 3) & 0x0F) | (((b + s + 5) & 0x0F) << 4)) as u8);
                        }
                        for j in 0..128 {
                            let lo = ((b * 3 + j) & 0x0F) as u8;
                            let hi = ((b * 7 + j + 2) & 0x0F) as u8;
                            packed.push(lo | (hi << 4));
                        }
                    }
                    QuantScheme::GgufQ8_0 => {
                        packed.extend_from_slice(&0x2C00u16.to_le_bytes());
                        for j in 0..32 {
                            packed.push((((b * 11 + j * 7) % 100) as i32 - 50) as i8 as u8);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let mut expected = vec![0f32; m * n];
            rlx_cpu::gguf_matmul::gguf_matmul_bt(&x, &packed, &mut expected, m, k, n, scheme);

            let mut g = Graph::new("dense_mma_test");
            let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
            let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
            let y = g.add_node(
                rlx_ir::Op::DequantMatMul { scheme },
                vec![x_in, w_param],
                Shape::new(&[m, n], DType::F32),
            );
            g.set_outputs(vec![y]);
            let mut exe = CudaExecutable::compile(g);
            exe.set_param_bytes("w_q", &packed);
            let out = exe.run(&[("x", &x)]);
            let (mut worst_i, mut worst_ratio) = (0usize, 0.0f32);
            for (i, (&got_v, &want_v)) in out[0].iter().zip(expected.iter()).enumerate() {
                let ratio = (got_v - want_v).abs() / 2e-2f32.max(1e-2 * want_v.abs());
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_i = i;
                }
            }
            assert!(
                close_rel(&out[0], &expected, 2e-2, 1e-2),
                "{scheme:?} m={m} dense_mma mismatch: worst_i={worst_i} (r={}, c={}) got={} want={} ratio={worst_ratio}",
                worst_i / n,
                worst_i % n,
                out[0][worst_i],
                expected[worst_i]
            );
        }
    }
}

fn fill_k_quant_blocks(scheme: QuantScheme, blocks: usize) -> Vec<u8> {
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let mut packed = Vec::with_capacity(blocks * block_bytes);
    for b in 0..blocks {
        match scheme {
            QuantScheme::GgufQ4K => {
                // d=0.0009765625 (0x1800), dmin=0.000244140625 (0x1400)
                packed.extend_from_slice(&0x1800u16.to_le_bytes());
                packed.extend_from_slice(&0x1400u16.to_le_bytes());
                for j in 0..12 {
                    packed.push(((b * 37 + j * 53 + 17) & 0xFF) as u8);
                }
                for j in 0..128 {
                    let lo = ((b * 3 + j) & 0x0F) as u8;
                    let hi = ((b * 7 + j + 2) & 0x0F) as u8;
                    packed.push(lo | (hi << 4));
                }
            }
            QuantScheme::GgufQ5K => {
                packed.extend_from_slice(&0x1800u16.to_le_bytes());
                packed.extend_from_slice(&0x1400u16.to_le_bytes());
                for j in 0..12 {
                    packed.push(((b * 41 + j * 59 + 23) & 0xFF) as u8);
                }
                for j in 0..32 {
                    packed.push(((b * 11 + j * 9) & 0xFF) as u8);
                }
                for j in 0..128 {
                    let lo = ((b * 5 + j) & 0x0F) as u8;
                    let hi = ((b * 3 + j + 1) & 0x0F) as u8;
                    packed.push(lo | (hi << 4));
                }
            }
            QuantScheme::GgufQ6K => {
                for j in 0..128 {
                    packed.push(((b * 13 + j * 3) & 0xFF) as u8);
                }
                for j in 0..64 {
                    packed.push(((b * 7 + j * 5) & 0xFF) as u8);
                }
                for j in 0..16 {
                    packed.push(((b * 37 + j * 53 + 128) & 0xFF) as u8);
                }
                // f16 d = 0.0009765625 (0x1800)
                packed.extend_from_slice(&0x1800u16.to_le_bytes());
            }
            QuantScheme::GgufQ8_0 => {
                packed.extend_from_slice(&0x2C00u16.to_le_bytes());
                for j in 0..32 {
                    packed.push((((b * 11 + j * 7) % 100) as i32 - 50) as i8 as u8);
                }
            }
            _ => unreachable!(),
        }
    }
    packed
}

#[test]
fn dequant_dense_mma_tail_n_not_div8() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let k = 256usize;
    let n = 260usize;

    let dm = 128usize;
    let x_d: Vec<f32> = (0..dm * k)
        .map(|i| ((i as f32) * 0.011).sin() * 0.4)
        .collect();
    let scheme_d = QuantScheme::GgufQ8_0;
    let blocks_d = (n * k) / (scheme_d.gguf_block_size() as usize);
    let packed_d = fill_k_quant_blocks(scheme_d, blocks_d);
    let mut expected_d = vec![0f32; dm * n];
    rlx_cpu::gguf_matmul::gguf_matmul_bt(&x_d, &packed_d, &mut expected_d, dm, k, n, scheme_d);
    let mut g_d = Graph::new("dense_mma_n260_test");
    let x_in_d = g_d.input("x", Shape::new(&[dm, k], DType::F32));
    let w_d = g_d.param("w_q", Shape::new(&[packed_d.len()], DType::U8));
    let y_d = g_d.add_node(
        rlx_ir::Op::DequantMatMul { scheme: scheme_d },
        vec![x_in_d, w_d],
        Shape::new(&[dm, n], DType::F32),
    );
    g_d.set_outputs(vec![y_d]);
    let mut exe_d = CudaExecutable::compile(g_d);
    exe_d.set_param_bytes("w_q", &packed_d);
    let out_d = exe_d.run(&[("x", &x_d)]);
    assert!(
        close_rel(&out_d[0], &expected_d, 2e-2, 1e-2),
        "Q8_0 dense_mma n={n} mismatch"
    );

    let gm = 64usize;
    let num_experts = 2usize;
    let x_g: Vec<f32> = (0..gm * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.4)
        .collect();
    let idx_g: Vec<f32> = (0..gm).map(|r| (r % num_experts) as f32).collect();
    let scheme_g = QuantScheme::GgufQ4K;
    let blocks_g = (num_experts * n * k) / (scheme_g.gguf_block_size() as usize);
    let packed_g = fill_k_quant_blocks(scheme_g, blocks_g);
    let mut expected_g = vec![0f32; gm * n];
    rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
        &x_g,
        &packed_g,
        &idx_g,
        &mut expected_g,
        gm,
        k,
        n,
        num_experts,
        scheme_g,
    );
    let mut g_g = Graph::new("grouped_mma_n260_test");
    let x_in_g = g_g.input("x", Shape::new(&[gm, k], DType::F32));
    let w_g = g_g.param("w_q", Shape::new(&[packed_g.len()], DType::U8));
    let idx_in_g = g_g.input("idx", Shape::new(&[gm], DType::F32));
    let y_g = g_g.add_node(
        rlx_ir::Op::DequantGroupedMatMul { scheme: scheme_g },
        vec![x_in_g, w_g, idx_in_g],
        Shape::new(&[gm, n], DType::F32),
    );
    g_g.set_outputs(vec![y_g]);
    let mut exe_g = CudaExecutable::compile(g_g);
    exe_g.set_param_bytes("w_q", &packed_g);
    let out_g = exe_g.run(&[("x", &x_g), ("idx", &idx_g)]);
    assert!(
        close_rel(&out_g[0], &expected_g, 2e-2, 1e-2),
        "Q4_K grouped_mma n={n} mismatch"
    );
}

#[test]
fn dequant_grouped_mma_matches_cpu_q4k_q5k_q6k() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let m = 192usize;
    let k = 512usize;
    let n = 128usize;
    let num_experts = 4usize;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.4)
        .collect();
    let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % num_experts) as f32).collect();

    for scheme in [
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ5K,
        QuantScheme::GgufQ6K,
    ] {
        let block_elems = scheme.gguf_block_size() as usize;
        let blocks = (num_experts * n * k) / block_elems;
        let packed = fill_k_quant_blocks(scheme, blocks);
        let mut expected = vec![0f32; m * n];
        rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
            &x,
            &packed,
            &idx,
            &mut expected,
            m,
            k,
            n,
            num_experts,
            scheme,
        );

        let mut g = Graph::new("grouped_mma_k_quant_test");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let w_param = g.param("w_q", Shape::new(&[packed.len()], DType::U8));
        let idx_in = g.input("idx", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            rlx_ir::Op::DequantGroupedMatMul { scheme },
            vec![x_in, w_param, idx_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);
        let mut exe = CudaExecutable::compile(g);
        exe.set_param_bytes("w_q", &packed);
        let out = exe.run(&[("x", &x), ("idx", &idx)]);
        let (mut worst_i, mut worst_ratio) = (0usize, 0.0f32);
        for (i, (&got_v, &want_v)) in out[0].iter().zip(expected.iter()).enumerate() {
            let ratio = (got_v - want_v).abs() / 2e-2f32.max(1e-2 * want_v.abs());
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_i = i;
            }
        }
        assert!(
            close_rel(&out[0], &expected, 2e-2, 1e-2),
            "{scheme:?} grouped_mma mismatch: worst_i={worst_i} (r={}, c={}) got={} want={} ratio={worst_ratio}",
            worst_i / n,
            worst_i % n,
            out[0][worst_i],
            expected[worst_i]
        );
    }
}
