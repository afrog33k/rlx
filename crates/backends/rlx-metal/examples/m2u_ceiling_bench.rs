//! M2 Ultra hardware-ceiling & dual-die / format microbenchmark (T-3213 Step 1C).
//!
//! Measures directly on Metal hardware:
//!   A. Quant format throughput (SLC-hot vs DRAM-cold >= 260 MiB) at exact Qwen4-35B-A3B shapes:
//!      MlxAffine(4, g=64) vs GgufIQ4XS / GgufQ4K / GgufQ5K / GgufQ6K / GgufQ8_0, including LM head (248320).
//!   B. Dual-die 76-core threadgroup saturation sweep across n = 256..16384 for m = 1, 4, 8.
//!   C. Grouped MoE (256 experts, top_k=8, k=2048, inter=512 -> 2048) for GGUF (IQ4_XS+Q4_K) vs MlxAffine(4, g=64).
//!   D. Optional `--hold-secs S` DRAM-streaming loop for concurrent Dual-ANE overlap testing.

#![cfg(target_os = "macos")]

use std::time::Instant;

use rlx_gguf::GgmlType;
use rlx_ir::op::{Activation, BinaryOp, MaskKind, ReduceOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};
use serde_json::{Value, json};

#[derive(Clone, Copy)]
enum Fmt {
    MlxAffine4G64,
    Gguf(GgmlType, QuantScheme, &'static str),
}

impl Fmt {
    fn name(self) -> &'static str {
        match self {
            Fmt::MlxAffine4G64 => "MlxAffine4_g64",
            Fmt::Gguf(_, _, label) => label,
        }
    }

    fn scheme(self) -> QuantScheme {
        match self {
            Fmt::MlxAffine4G64 => QuantScheme::MlxAffine {
                bits: 4,
                group_size: 64,
            },
            Fmt::Gguf(_, scheme, _) => scheme,
        }
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| (((x.to_bits()) >> 16) as u16).to_le_bytes())
        .collect()
}

fn make_gguf_weights(k: usize, n: usize, ggml: GgmlType) -> Vec<u8> {
    // Fast deterministic block synthesis for huge matrices (e.g. LM head 248320x2048),
    // exact rlx_gguf::quantize for <= 8192 cols.
    if n <= 16384 {
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 29 + 13) % 247) as f32 - 123.0) * 0.004)
            .collect();
        return rlx_gguf::quantize(&w, ggml).expect("quantize gguf");
    }
    let bpb = match ggml {
        GgmlType::Q4K => 144usize,
        GgmlType::Q5K => 176,
        GgmlType::Q6K => 210,
        GgmlType::Q8_0 => 34,
        GgmlType::IQ4XS => 136,
        _ => panic!("unsupported huge type"),
    };
    let elems_per_blk = match ggml {
        GgmlType::Q8_0 => 32usize,
        _ => 256,
    };
    let total_blks = (n * k) / elems_per_blk;
    let mut out = vec![0u8; total_blks * bpb];
    for blk in 0..total_blks {
        let off = blk * bpb;
        out[off] = 0x00;
        out[off + 1] = 0x3c; // f16 1.0
        if off + 5 < out.len() {
            out[off + 4] = ((blk * 37 + 11) & 0xff) as u8;
            out[off + 5] = ((blk * 53 + 7) & 0xff) as u8;
        }
    }
    out
}

fn bench_dense_format(
    fmt: Fmt,
    m: usize,
    k: usize,
    n: usize,
    cold_dram: bool,
    warmup: usize,
    iters: usize,
) -> Value {
    let scheme = fmt.scheme();
    let f = DType::F32;

    let (w_bytes, scales_bytes, biases_bytes, bytes_per_op): (Vec<u8>, Vec<u8>, Vec<u8>, usize) =
        match fmt {
            Fmt::MlxAffine4G64 => {
                let gs = 64usize;
                let ng = k / gs;
                let w_len = n * ng * (gs / 2);
                let mut wb = vec![0u8; w_len];
                for (i, b) in wb.iter_mut().step_by(7).enumerate() {
                    *b = ((i * 37 + 11) & 0xff) as u8;
                }
                let sc: Vec<f32> = (0..n * ng).map(|i| 0.02 + 0.001 * (i % 7) as f32).collect();
                let bi: Vec<f32> = (0..n * ng).map(|i| -0.04 + 0.001 * (i % 5) as f32).collect();
                let sc_b = f32_bytes(&sc);
                let bi_b = f32_bytes(&bi);
                let tot = wb.len() + sc_b.len() + bi_b.len();
                (wb, sc_b, bi_b, tot)
            }
            Fmt::Gguf(ggml, _, _) => {
                let wb = make_gguf_weights(k, n, ggml);
                let tot = wb.len();
                (wb, Vec::new(), Vec::new(), tot)
            }
        };

    // Exceed 96 MiB SLC (>= 260 MiB) when cold_dram == true.
    let target_bytes: usize = if cold_dram { 280 * 1024 * 1024 } else { 32 * 1024 * 1024 };
    let reps = if cold_dram {
        target_bytes.div_ceil(bytes_per_op).clamp(1, 64)
    } else {
        target_bytes.div_ceil(bytes_per_op).clamp(1, 32)
    };
    let n_unique = if cold_dram { reps } else { 1 };

    let mut g = Graph::new("ceiling_dense");
    let x = g.input("x", Shape::new(&[m, k], f));
    let mut w_params = Vec::with_capacity(n_unique);
    let mut s_params = Vec::with_capacity(n_unique);
    let mut z_params = Vec::with_capacity(n_unique);

    match fmt {
        Fmt::MlxAffine4G64 => {
            let ng = k / 64;
            for u in 0..n_unique {
                let wp = g.param(format!("w{u}"), Shape::new(&[w_bytes.len()], DType::U8));
                let sp = g.param(format!("s{u}"), Shape::new(&[n, ng], DType::F32));
                let zp = g.param(format!("z{u}"), Shape::new(&[n, ng], DType::F32));
                w_params.push(wp);
                s_params.push(sp);
                z_params.push(zp);
            }
        }
        Fmt::Gguf(_, _, _) => {
            for u in 0..n_unique {
                let wp = g.param(format!("w{u}"), Shape::new(&[w_bytes.len()], DType::U8));
                w_params.push(wp);
            }
        }
    }

    let mut acc = None;
    for r in 0..reps {
        let u = r % n_unique;
        let y = match fmt {
            Fmt::MlxAffine4G64 => g.add_node(
                Op::DequantMatMul { scheme },
                vec![x, w_params[u], s_params[u], z_params[u]],
                Shape::new(&[m, n], f),
            ),
            Fmt::Gguf(_, _, _) => g.add_node(
                Op::DequantMatMul { scheme },
                vec![x, w_params[u]],
                Shape::new(&[m, n], f),
            ),
        };
        acc = Some(match acc {
            None => y,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, y], Shape::new(&[m, n], f)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let mut sess = Session::new(Device::Metal).compile(g);
    for u in 0..n_unique {
        sess.set_param_typed(&format!("w{u}"), &w_bytes, DType::U8);
        if matches!(fmt, Fmt::MlxAffine4G64) {
            sess.set_param_typed(&format!("s{u}"), &scales_bytes, DType::F32);
            sess.set_param_typed(&format!("z{u}"), &biases_bytes, DType::F32);
        }
    }

    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
    for _ in 0..warmup {
        let out = sess.run(&[("x", x_data.as_slice())]).remove(0);
        std::hint::black_box(&out);
    }

    let mut samples_s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = sess.run(&[("x", x_data.as_slice())]).remove(0);
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        samples_s.push(dt);
    }
    samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_s = samples_s[0];
    let med_s = samples_s[samples_s.len() / 2];

    let total_bytes = (bytes_per_op as f64) * (reps as f64);
    let min_gb_s = total_bytes / min_s / 1e9;
    let med_gb_s = total_bytes / med_s / 1e9;
    let med_op_ms = (med_s * 1e3) / (reps as f64);
    let min_op_ms = (min_s * 1e3) / (reps as f64);

    json!({
        "format": fmt.name(),
        "mode": if cold_dram { "cold_dram" } else { "hot_slc" },
        "m": m,
        "k": k,
        "n": n,
        "reps": reps,
        "n_unique": n_unique,
        "bytes_per_op_mib": (bytes_per_op as f64) / (1024.0 * 1024.0),
        "unique_footprint_mib": (bytes_per_op * n_unique) as f64 / (1024.0 * 1024.0),
        "med_op_ms": (med_op_ms * 1000.0).round() / 1000.0,
        "min_op_ms": (min_op_ms * 1000.0).round() / 1000.0,
        "med_gb_s": (med_gb_s * 10.0).round() / 10.0,
        "min_gb_s": (min_gb_s * 10.0).round() / 10.0,
        "pct_of_800gbs": (min_gb_s / 800.0 * 1000.0).round() / 10.0,
        "proj_40layers_ms": (med_op_ms * 40.0 * 100.0).round() / 100.0,
    })
}

fn synth_iq4xs_experts(e: usize, rows_per_e: usize, cols: usize, seed: u32) -> Vec<u8> {
    let nb = cols / 256;
    let row_bytes = nb * 136;
    let mut out = vec![0u8; e * rows_per_e * row_bytes];
    for (i, b) in out.iter_mut().step_by(5).enumerate() {
        *b = ((i as u32).wrapping_mul(seed).wrapping_add(17) & 0xff) as u8;
    }
    for blk_idx in 0..(e * rows_per_e * nb) {
        let off = blk_idx * 136;
        let d = half::f16::from_f32(0.004 * (((blk_idx % 7) as f32) + 1.0)).to_le_bytes();
        out[off] = d[0];
        out[off + 1] = d[1];
    }
    out
}

fn synth_q4k_experts(e: usize, rows_per_e: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 256;
    let row_bytes = nb * 144;
    let mut out = vec![0u8; e * rows_per_e * row_bytes];
    for (i, b) in out.iter_mut().step_by(5).enumerate() {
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
}

fn make_route_indices(m_tok: usize, top_k: usize, unique_target: usize) -> (Vec<f32>, usize) {
    let total_rows = m_tok * top_k;
    let mut e_idx = Vec::with_capacity(total_rows);
    let u = unique_target.min(total_rows).max(1);
    for r in 0..total_rows {
        let val = if r < u { r } else { r % u };
        e_idx.push(val as f32);
    }
    (e_idx, u)
}

fn bench_grouped_moe_gguf(m_tok: usize, unique_target: usize, warmup: usize, iters: usize) -> Value {
    let (top_k, k, inter, out_n, e) = (8usize, 2048usize, 512usize, 2048usize, 256usize);
    let m_rows = m_tok * top_k;
    let (e_idx, actual_unique) = make_route_indices(m_tok, top_k, unique_target);

    let wg = synth_iq4xs_experts(e, inter, k, 37);
    let wu = synth_iq4xs_experts(e, inter, k, 71);
    let wd = synth_q4k_experts(e, out_n, inter);

    // Build 2 independent expert layers to get real GPU span > dispatch floor without exhausting RAM.
    let reps = 2usize;
    let mut g = Graph::new("ceiling_moe_gguf");
    let f = DType::F32;
    let x_in = g.input("x", Shape::new(&[m_rows, k], f));
    let e_in = g.input("e", Shape::new(&[m_rows], f));
    let mut acc = None;
    for r in 0..reps {
        let wg_p = g.param(format!("wg{r}"), Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param(format!("wu{r}"), Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param(format!("wd{r}"), Shape::new(&[wd.len()], DType::U8));
        let gate = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m_rows, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m_rows, inter], f),
        );
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![act, wd_p, e_in],
            Shape::new(&[m_rows, out_n], f),
        );
        acc = Some(match acc {
            None => down,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, down], Shape::new(&[m_rows, out_n], f)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let mut sess = Session::new(Device::Metal).compile(g);
    for r in 0..reps {
        sess.set_param_typed(&format!("wg{r}"), &wg, DType::U8);
        sess.set_param_typed(&format!("wu{r}"), &wu, DType::U8);
        sess.set_param_typed(&format!("wd{r}"), &wd, DType::U8);
    }

    let x_data: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.011).sin()).collect();
    for _ in 0..warmup {
        let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
        std::hint::black_box(&out);
    }
    let mut samples_s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        samples_s.push(dt);
    }
    samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_layer_ms = (samples_s[samples_s.len() / 2] * 1e3) / (reps as f64);
    let min_layer_ms = (samples_s[0] * 1e3) / (reps as f64);
    // Unique bytes touched per layer: (wg + wu + wd) / 256 * actual_unique
    let layer_bytes = ((wg.len() + wu.len() + wd.len()) / e) * actual_unique;
    let med_gb_s = (layer_bytes as f64) / (med_layer_ms * 1e-3) / 1e9;

    json!({
        "kind": "gguf_iq4xs_gu_q4k_down",
        "m_tok": m_tok,
        "m_rows": m_rows,
        "unique_experts": actual_unique,
        "layer_unique_mib": (layer_bytes as f64) / (1024.0 * 1024.0),
        "med_layer_ms": (med_layer_ms * 1000.0).round() / 1000.0,
        "min_layer_ms": (min_layer_ms * 1000.0).round() / 1000.0,
        "eff_unique_gb_s": (med_gb_s * 10.0).round() / 10.0,
        "proj_40layers_ms": (med_layer_ms * 40.0 * 100.0).round() / 100.0,
    })
}

fn bench_grouped_moe_gguf_parts(
    m_tok: usize,
    unique_target: usize,
    warmup: usize,
    iters: usize,
) -> Value {
    let (top_k, k, inter, out_n, e) = (8usize, 2048usize, 512usize, 2048usize, 256usize);
    let m_rows = m_tok * top_k;
    let (e_idx, actual_unique) = make_route_indices(m_tok, top_k, unique_target);

    let wg = synth_iq4xs_experts(e, inter, k, 37);
    let wu = synth_iq4xs_experts(e, inter, k, 71);
    let wd = synth_q4k_experts(e, out_n, inter);

    let reps = 2usize;
    let f = DType::F32;

    // 1. gu_only: gate (IQ4_XS) + up (IQ4_XS) + Silu + Mul -> [m_rows, inter]
    let (gu_med_ms, gu_min_ms) = {
        let mut g = Graph::new("ceiling_moe_gu_only");
        let x_in = g.input("x", Shape::new(&[m_rows, k], f));
        let e_in = g.input("e", Shape::new(&[m_rows], f));
        let mut acc = None;
        for r in 0..reps {
            let wg_p = g.param(format!("wg{r}"), Shape::new(&[wg.len()], DType::U8));
            let wu_p = g.param(format!("wu{r}"), Shape::new(&[wu.len()], DType::U8));
            let gate = g.add_node(
                Op::DequantGroupedMatMul {
                    scheme: QuantScheme::GgufIQ4XS,
                },
                vec![x_in, wg_p, e_in],
                Shape::new(&[m_rows, inter], f),
            );
            let up = g.add_node(
                Op::DequantGroupedMatMul {
                    scheme: QuantScheme::GgufIQ4XS,
                },
                vec![x_in, wu_p, e_in],
                Shape::new(&[m_rows, inter], f),
            );
            let silu = g.add_node(
                Op::Activation(Activation::Silu),
                vec![gate],
                Shape::new(&[m_rows, inter], f),
            );
            let act = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![silu, up],
                Shape::new(&[m_rows, inter], f),
            );
            acc = Some(match acc {
                None => act,
                Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, act], Shape::new(&[m_rows, inter], f)),
            });
        }
        g.set_outputs(vec![acc.unwrap()]);
        let mut sess = Session::new(Device::Metal).compile(g);
        for r in 0..reps {
            sess.set_param_typed(&format!("wg{r}"), &wg, DType::U8);
            sess.set_param_typed(&format!("wu{r}"), &wu, DType::U8);
        }
        let x_data: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.011).sin()).collect();
        for _ in 0..warmup {
            let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
            std::hint::black_box(&out);
        }
        let mut samples_s = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&out);
            samples_s.push(dt);
        }
        samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ((samples_s[samples_s.len() / 2] * 1e3) / (reps as f64), (samples_s[0] * 1e3) / (reps as f64))
    };

    // 2. down_only: down (Q4_K) [m_rows, inter] -> [m_rows, out_n]
    let (down_med_ms, down_min_ms) = {
        let mut g = Graph::new("ceiling_moe_down_only");
        let x_in = g.input("x", Shape::new(&[m_rows, inter], f));
        let e_in = g.input("e", Shape::new(&[m_rows], f));
        let mut acc = None;
        for r in 0..reps {
            let wd_p = g.param(format!("wd{r}"), Shape::new(&[wd.len()], DType::U8));
            let down = g.add_node(
                Op::DequantGroupedMatMul {
                    scheme: QuantScheme::GgufQ4K,
                },
                vec![x_in, wd_p, e_in],
                Shape::new(&[m_rows, out_n], f),
            );
            acc = Some(match acc {
                None => down,
                Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, down], Shape::new(&[m_rows, out_n], f)),
            });
        }
        g.set_outputs(vec![acc.unwrap()]);
        let mut sess = Session::new(Device::Metal).compile(g);
        for r in 0..reps {
            sess.set_param_typed(&format!("wd{r}"), &wd, DType::U8);
        }
        let x_data: Vec<f32> = (0..m_rows * inter).map(|i| ((i as f32) * 0.017).cos()).collect();
        for _ in 0..warmup {
            let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
            std::hint::black_box(&out);
        }
        let mut samples_s = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&out);
            samples_s.push(dt);
        }
        samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ((samples_s[samples_s.len() / 2] * 1e3) / (reps as f64), (samples_s[0] * 1e3) / (reps as f64))
    };

    let gu_40l = gu_med_ms * 40.0;
    let down_40l = down_med_ms * 40.0;
    json!({
        "kind": "gguf_iq4xs_gu_vs_q4k_down_parts",
        "m_tok": m_tok,
        "m_rows": m_rows,
        "unique_experts": actual_unique,
        "gu_med_layer_ms": (gu_med_ms * 1000.0).round() / 1000.0,
        "gu_min_layer_ms": (gu_min_ms * 1000.0).round() / 1000.0,
        "gu_proj_40l_ms": (gu_40l * 100.0).round() / 100.0,
        "down_med_layer_ms": (down_med_ms * 1000.0).round() / 1000.0,
        "down_min_layer_ms": (down_min_ms * 1000.0).round() / 1000.0,
        "down_proj_40l_ms": (down_40l * 100.0).round() / 100.0,
        "sum_proj_40l_ms": ((gu_40l + down_40l) * 100.0).round() / 100.0,
    })
}

fn bench_grouped_moe_mlx(m_tok: usize, unique_target: usize, warmup: usize, iters: usize) -> Value {
    let (top_k, k, inter, out_n, e, gs) = (8usize, 2048usize, 512usize, 2048usize, 256usize, 64usize);
    let m_rows = m_tok * top_k;
    let (e_idx, actual_unique) = make_route_indices(m_tok, top_k, unique_target);

    let gu_w_bytes = e * inter * (k / 2);
    let gu_ng = k / gs;
    let gu_sc_len = e * inter * gu_ng;
    let d_w_bytes = e * out_n * (inter / 2);
    let d_ng = inter / gs;
    let d_sc_len = e * out_n * d_ng;

    let mut wg = vec![0u8; gu_w_bytes];
    for (i, b) in wg.iter_mut().step_by(7).enumerate() {
        *b = ((i * 29 + 3) & 0xff) as u8;
    }
    let wu = wg.clone();
    let mut wd = vec![0u8; d_w_bytes];
    for (i, b) in wd.iter_mut().step_by(7).enumerate() {
        *b = ((i * 41 + 5) & 0xff) as u8;
    }
    let gu_sc_b = bf16_bytes(&vec![0.02f32; gu_sc_len]);
    let gu_bi_b = bf16_bytes(&vec![-0.01f32; gu_sc_len]);
    let d_sc_b = bf16_bytes(&vec![0.02f32; d_sc_len]);
    let d_bi_b = bf16_bytes(&vec![-0.01f32; d_sc_len]);

    let scheme = QuantScheme::MlxAffine {
        bits: 4,
        group_size: gs as u32,
    };
    let reps = 2usize;
    let mut g = Graph::new("ceiling_moe_mlx");
    let f = DType::F32;
    let x_in = g.input("x", Shape::new(&[m_rows, k], f));
    let e_in = g.input("e", Shape::new(&[m_rows], f));
    let mut acc = None;
    for r in 0..reps {
        let wg_p = g.param(format!("wg{r}"), Shape::new(&[wg.len()], DType::U8));
        let wu_p = g.param(format!("wu{r}"), Shape::new(&[wu.len()], DType::U8));
        let wd_p = g.param(format!("wd{r}"), Shape::new(&[wd.len()], DType::U8));
        let gsc = g.param(format!("gsc{r}"), Shape::new(&[e, inter, gu_ng], DType::BF16));
        let gbi = g.param(format!("gbi{r}"), Shape::new(&[e, inter, gu_ng], DType::BF16));
        let usc = g.param(format!("usc{r}"), Shape::new(&[e, inter, gu_ng], DType::BF16));
        let ubi = g.param(format!("ubi{r}"), Shape::new(&[e, inter, gu_ng], DType::BF16));
        let dsc = g.param(format!("dsc{r}"), Shape::new(&[e, out_n, d_ng], DType::BF16));
        let dbi = g.param(format!("dbi{r}"), Shape::new(&[e, out_n, d_ng], DType::BF16));

        let gate = g.add_node(
            Op::DequantGroupedMatMulMlx { scheme },
            vec![x_in, wg_p, gsc, gbi, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let up = g.add_node(
            Op::DequantGroupedMatMulMlx { scheme },
            vec![x_in, wu_p, usc, ubi, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m_rows, inter], f),
        );
        let act = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m_rows, inter], f),
        );
        let down = g.add_node(
            Op::DequantGroupedMatMulMlx { scheme },
            vec![act, wd_p, dsc, dbi, e_in],
            Shape::new(&[m_rows, out_n], f),
        );
        acc = Some(match acc {
            None => down,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, down], Shape::new(&[m_rows, out_n], f)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let mut sess = Session::new(Device::Metal).compile(g);
    for r in 0..reps {
        sess.set_param_typed(&format!("wg{r}"), &wg, DType::U8);
        sess.set_param_typed(&format!("wu{r}"), &wu, DType::U8);
        sess.set_param_typed(&format!("wd{r}"), &wd, DType::U8);
        sess.set_param_typed(&format!("gsc{r}"), &gu_sc_b, DType::BF16);
        sess.set_param_typed(&format!("gbi{r}"), &gu_bi_b, DType::BF16);
        sess.set_param_typed(&format!("usc{r}"), &gu_sc_b, DType::BF16);
        sess.set_param_typed(&format!("ubi{r}"), &gu_bi_b, DType::BF16);
        sess.set_param_typed(&format!("dsc{r}"), &d_sc_b, DType::BF16);
        sess.set_param_typed(&format!("dbi{r}"), &d_bi_b, DType::BF16);
    }

    let x_data: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.011).sin()).collect();
    for _ in 0..warmup {
        let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
        std::hint::black_box(&out);
    }
    let mut samples_s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())]).remove(0);
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        samples_s.push(dt);
    }
    samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_layer_ms = (samples_s[samples_s.len() / 2] * 1e3) / (reps as f64);
    let min_layer_ms = (samples_s[0] * 1e3) / (reps as f64);
    let layer_bytes =
        ((gu_w_bytes * 2 + d_w_bytes + (gu_sc_b.len() * 4 + d_sc_b.len() * 2)) / e) * actual_unique;
    let med_gb_s = (layer_bytes as f64) / (med_layer_ms * 1e-3) / 1e9;

    json!({
        "kind": "mlx_affine4_g64_grouped_current",
        "m_tok": m_tok,
        "m_rows": m_rows,
        "unique_experts": actual_unique,
        "layer_unique_mib": (layer_bytes as f64) / (1024.0 * 1024.0),
        "med_layer_ms": (med_layer_ms * 1000.0).round() / 1000.0,
        "min_layer_ms": (min_layer_ms * 1000.0).round() / 1000.0,
        "eff_unique_gb_s": (med_gb_s * 10.0).round() / 10.0,
        "proj_40layers_ms": (med_layer_ms * 40.0 * 100.0).round() / 100.0,
    })
}

fn run_stream_hold(secs: f64) -> Value {
    let scheme = QuantScheme::MlxAffine {
        bits: 4,
        group_size: 64,
    };
    let (m, k, n) = (4usize, 2048usize, 8192usize);
    let ng = k / 64;
    let w_len = n * ng * 32;
    let mut wb = vec![0u8; w_len];
    for (i, b) in wb.iter_mut().step_by(7).enumerate() {
        *b = ((i * 37 + 11) & 0xff) as u8;
    }
    let sc_b = f32_bytes(&vec![0.02f32; n * ng]);
    let bi_b = f32_bytes(&vec![-0.04f32; n * ng]);
    let reps = 28usize; // ~28 * 9 MiB = ~252 MiB unique weights
    let mut g = Graph::new("stream_hold");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut acc = None;
    for u in 0..reps {
        let wp = g.param(format!("w{u}"), Shape::new(&[wb.len()], DType::U8));
        let sp = g.param(format!("s{u}"), Shape::new(&[n, ng], DType::F32));
        let zp = g.param(format!("z{u}"), Shape::new(&[n, ng], DType::F32));
        let y = g.add_node(Op::DequantMatMul { scheme }, vec![x, wp, sp, zp], Shape::new(&[m, n], DType::F32));
        acc = Some(match acc {
            None => y,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, y], Shape::new(&[m, n], DType::F32)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);
    let mut sess = Session::new(Device::Metal).compile(g);
    for u in 0..reps {
        sess.set_param_typed(&format!("w{u}"), &wb, DType::U8);
        sess.set_param_typed(&format!("s{u}"), &sc_b, DType::F32);
        sess.set_param_typed(&format!("z{u}"), &bi_b, DType::F32);
    }
    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut lat_ms = Vec::new();
    let t_start = Instant::now();
    while t_start.elapsed().as_secs_f64() < secs {
        let t0 = Instant::now();
        let out = sess.run(&[("x", x_data.as_slice())]).remove(0);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&out);
        lat_ms.push(dt);
    }
    lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = lat_ms[lat_ms.len() / 2];
    let bytes = ((wb.len() + sc_b.len() + bi_b.len()) * reps) as f64;
    json!({
        "iters": lat_ms.len(),
        "med_ms": (med * 100.0).round() / 100.0,
        "med_gb_s": (bytes / (med * 1e-3) / 1e9 * 10.0).round() / 10.0,
    })
}

fn bench_prefill_moe_suite(m_tok: usize, warmup: usize, iters: usize) -> Vec<Value> {
    let (top_k, k, inter, out_n, e) = (8usize, 2048usize, 512usize, 2048usize, 256usize);
    let m_rows = m_tok * top_k;
    let (e_idx, actual_unique) = make_route_indices(m_tok, top_k, 256);

    let wg = synth_iq4xs_experts(e, inter, k, 37);
    let wu = synth_iq4xs_experts(e, inter, k, 71);
    let wd = synth_q4k_experts(e, out_n, inter);
    let x_gu: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.011).sin()).collect();
    let x_dn: Vec<f32> = (0..m_rows * inter).map(|i| ((i as f32) * 0.017).cos()).collect();

    let f = DType::F32;
    let mut g_gu = Graph::new("prefill_moe_gu");
    {
        let x_in = g_gu.input("x", Shape::new(&[m_rows, k], f));
        let e_in = g_gu.input("e", Shape::new(&[m_rows], f));
        let wg_p = g_gu.param("wg", Shape::new(&[wg.len()], DType::U8));
        let wu_p = g_gu.param("wu", Shape::new(&[wu.len()], DType::U8));
        let gate = g_gu.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wg_p, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let up = g_gu.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufIQ4XS,
            },
            vec![x_in, wu_p, e_in],
            Shape::new(&[m_rows, inter], f),
        );
        let silu = g_gu.add_node(
            Op::Activation(Activation::Silu),
            vec![gate],
            Shape::new(&[m_rows, inter], f),
        );
        let act = g_gu.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![silu, up],
            Shape::new(&[m_rows, inter], f),
        );
        g_gu.set_outputs(vec![act]);
    }

    let mut g_dn = Graph::new("prefill_moe_dn");
    {
        let x_in = g_dn.input("x", Shape::new(&[m_rows, inter], f));
        let e_in = g_dn.input("e", Shape::new(&[m_rows], f));
        let wd_p = g_dn.param("wd", Shape::new(&[wd.len()], DType::U8));
        let down = g_dn.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_in, wd_p, e_in],
            Shape::new(&[m_rows, out_n], f),
        );
        g_dn.set_outputs(vec![down]);
    }

    let arms: [(&str, Option<(&str, &str, &str, &str)>); 6] = [
        ("swz64x32", Some(("0", "1", "1", "1"))),
        ("bm16_bk32", Some(("1", "0", "1", "1"))),
        ("bm16_bk64", Some(("1", "0", "1", "0"))),
        ("bm32_bk64", Some(("0", "0", "1", "1"))),
        ("bm32_steel", Some(("0", "0", "0", "1"))),
        ("auto_default", None),
    ];

    let mut ref_gu: Option<Vec<f32>> = None;
    let mut ref_dn: Option<Vec<f32>> = None;
    let mut ref_gu_abs_max = 1.0f32;
    let mut ref_dn_abs_max = 1.0f32;
    let mut results = Vec::with_capacity(arms.len());

    for &(arm, overrides) in &arms {
        let _e1 = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
        let _e2 = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
        let _e3 = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let (_e4, _e5, _e6, _e7) = match overrides {
            Some((bm16, swz, bk64, g_bk32)) => (
                rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", bm16),
                rlx_ir::env::scoped("RLX_METAL_MOE_SWZ", swz),
                rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", bk64),
                rlx_ir::env::scoped("RLX_METAL_MOE_GROUPED_BK32", g_bk32),
            ),
            None => (
                rlx_ir::env::scoped_remove("RLX_METAL_MOE_PREFILL_BM16"),
                rlx_ir::env::scoped_remove("RLX_METAL_MOE_SWZ"),
                rlx_ir::env::scoped_remove("RLX_METAL_MOE_COALESCED_BK64"),
                rlx_ir::env::scoped_remove("RLX_METAL_MOE_GROUPED_BK32"),
            ),
        };

        let (gu_min_ms, gu_med_ms, gu_out) = {
            let mut sess = Session::new(Device::Metal).compile(g_gu.clone());
            sess.set_param_typed("wg", &wg, DType::U8);
            sess.set_param_typed("wu", &wu, DType::U8);
            let mut last = Vec::new();
            for _ in 0..warmup {
                last = sess.run(&[("x", x_gu.as_slice()), ("e", e_idx.as_slice())]).remove(0);
                std::hint::black_box(&last);
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                last = sess.run(&[("x", x_gu.as_slice()), ("e", e_idx.as_slice())]).remove(0);
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(&last);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (samples[0], samples[samples.len() / 2], last)
        };

        let (dn_min_ms, dn_med_ms, dn_out) = {
            let mut sess = Session::new(Device::Metal).compile(g_dn.clone());
            sess.set_param_typed("wd", &wd, DType::U8);
            let mut last = Vec::new();
            for _ in 0..warmup {
                last = sess.run(&[("x", x_dn.as_slice()), ("e", e_idx.as_slice())]).remove(0);
                std::hint::black_box(&last);
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                last = sess.run(&[("x", x_dn.as_slice()), ("e", e_idx.as_slice())]).remove(0);
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(&last);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (samples[0], samples[samples.len() / 2], last)
        };

        let gu_max_diff = match &ref_gu {
            None => {
                ref_gu_abs_max = gu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                ref_gu = Some(gu_out);
                0.0f32
            }
            Some(r) => gu_out.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max),
        };
        let dn_max_diff = match &ref_dn {
            None => {
                ref_dn_abs_max = dn_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                ref_dn = Some(dn_out);
                0.0f32
            }
            Some(r) => dn_out.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max),
        };

        let total_ms = gu_med_ms + dn_med_ms;
        let total_min_ms = gu_min_ms + dn_min_ms;
        results.push(json!({
            "arm": arm,
            "m_tok": m_tok,
            "m_rows": m_rows,
            "unique_experts": actual_unique,
            "gate_up_med_ms": (gu_med_ms * 1000.0).round() / 1000.0,
            "down_med_ms": (dn_med_ms * 1000.0).round() / 1000.0,
            "total_med_ms": (total_ms * 1000.0).round() / 1000.0,
            "total_min_ms": (total_min_ms * 1000.0).round() / 1000.0,
            "proj_40layers_ms": (total_ms * 40.0 * 100.0).round() / 100.0,
            "gu_max_diff": gu_max_diff,
            "gu_rel_diff": gu_max_diff / ref_gu_abs_max,
            "down_max_diff": dn_max_diff,
            "down_rel_diff": dn_max_diff / ref_dn_abs_max,
        }));
    }
    results
}

fn bench_prefill_dense_shape(
    fmt: Fmt,
    m: usize,
    k: usize,
    n: usize,
    calls: usize,
    reps: usize,
    warmup: usize,
    iters: usize,
) -> Value {
    let scheme = fmt.scheme();
    let ggml = match fmt {
        Fmt::Gguf(g, _, _) => g,
        _ => panic!("prefill dense expects GGUF"),
    };
    let wb = make_gguf_weights(k, n, ggml);
    let mut g = Graph::new("prefill_dense_ab");
    let x_n = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut acc = None;
    for r in 0..reps {
        let wp = g.param(format!("w{r}"), Shape::new(&[wb.len()], DType::U8));
        let y = g.add_node(Op::DequantMatMul { scheme }, vec![x_n, wp], Shape::new(&[m, n], DType::F32));
        acc = Some(match acc {
            None => y,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, y], Shape::new(&[m, n], DType::F32)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);
    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();

    let run_arm = |mps_f16: Option<&str>, min_n: Option<&str>| -> (f64, Vec<f32>) {
        let _e1 = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");
        let _e2 = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let _e3 = match mps_f16 {
            Some(v) => rlx_ir::env::scoped("RLX_METAL_PREFILL_MPS_F16", v),
            None => rlx_ir::env::scoped_remove("RLX_METAL_PREFILL_MPS_F16"),
        };
        let _e4 = match min_n {
            Some(v) => rlx_ir::env::scoped("RLX_METAL_PREFILL_MPS_MIN_N", v),
            None => rlx_ir::env::scoped_remove("RLX_METAL_PREFILL_MPS_MIN_N"),
        };
        let mut sess = Session::new(Device::Metal).compile(g.clone());
        for r in 0..reps {
            sess.set_param_typed(&format!("w{r}"), &wb, DType::U8);
        }
        let mut last = Vec::new();
        for _ in 0..warmup {
            last = sess.run(&[("x", x_data.as_slice())]).remove(0);
            std::hint::black_box(&last);
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            last = sess.run(&[("x", x_data.as_slice())]).remove(0);
            samples.push((t0.elapsed().as_secs_f64() * 1e3) / (reps as f64));
            std::hint::black_box(&last);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (samples[samples.len() / 2], last)
    };

    let (auto_op_ms, out_auto) = run_arm(None, None);
    let (mps_on_op_ms, out_on) = run_arm(Some("1"), Some("256"));
    let (mps_off_op_ms, out_off) = run_arm(Some("0"), Some("256"));
    let max_diff = out_on.iter().zip(&out_off).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let auto_max_diff = out_auto.iter().zip(&out_on).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let auto_calls_ms = auto_op_ms * (calls as f64);
    let mps_on_calls_ms = mps_on_op_ms * (calls as f64);
    let mps_off_calls_ms = mps_off_op_ms * (calls as f64);
    let speedup = if mps_off_op_ms > 0.0 { mps_on_op_ms / mps_off_op_ms } else { 0.0 };

    json!({
        "format": fmt.name(),
        "m": m,
        "k": k,
        "n": n,
        "calls": calls,
        "auto_op_ms": (auto_op_ms * 1000.0).round() / 1000.0,
        "mps_on_op_ms": (mps_on_op_ms * 1000.0).round() / 1000.0,
        "mps_off_op_ms": (mps_off_op_ms * 1000.0).round() / 1000.0,
        "auto_calls_ms": (auto_calls_ms * 100.0).round() / 100.0,
        "mps_on_calls_ms": (mps_on_calls_ms * 100.0).round() / 100.0,
        "mps_off_calls_ms": (mps_off_calls_ms * 100.0).round() / 100.0,
        "speedup_mps_off": (speedup * 1000.0).round() / 1000.0,
        "max_diff": max_diff,
        "auto_max_diff": auto_max_diff,
    })
}

fn run_prefill_ceiling_bench() -> Value {
    // Throwaway pre-warm so GPU P-state clocks settle before auto_default runs.
    let _ = bench_prefill_moe_suite(512, 4, 4);
    let moe_512 = bench_prefill_moe_suite(512, 6, 15);
    let moe_1024 = bench_prefill_moe_suite(1024, 6, 15);

    let q5k = Fmt::Gguf(GgmlType::Q5K, QuantScheme::GgufQ5K, "GgufQ5K");
    let q8 = Fmt::Gguf(GgmlType::Q8_0, QuantScheme::GgufQ8_0, "GgufQ8_0");
    let dense_shapes = vec![
        bench_prefill_dense_shape(q5k, 512, 2048, 8192, 30, 4, 4, 11),
        bench_prefill_dense_shape(q8, 512, 4096, 2048, 40, 4, 4, 11),
        bench_prefill_dense_shape(q8, 512, 8192, 256, 81, 4, 4, 11),
        bench_prefill_dense_shape(q5k, 512, 2048, 4096, 30, 4, 4, 11),
        bench_prefill_dense_shape(q8, 512, 2048, 8192, 10, 4, 4, 11),
        bench_prefill_dense_shape(q8, 512, 2048, 512, 100, 4, 4, 11),
    ];

    let sum_auto_ms: f64 = dense_shapes.iter().map(|v| v["auto_calls_ms"].as_f64().unwrap_or(0.0)).sum();
    let sum_mps_on_ms: f64 = dense_shapes.iter().map(|v| v["mps_on_calls_ms"].as_f64().unwrap_or(0.0)).sum();
    let sum_mps_off_ms: f64 = dense_shapes.iter().map(|v| v["mps_off_calls_ms"].as_f64().unwrap_or(0.0)).sum();
    let sum_best_per_shape_ms: f64 = dense_shapes
        .iter()
        .map(|v| {
            let a = v["mps_on_calls_ms"].as_f64().unwrap_or(0.0);
            let b = v["mps_off_calls_ms"].as_f64().unwrap_or(0.0);
            a.min(b)
        })
        .sum();

    json!({
        "schema": "t3213.prefill_ceiling_bench.v1",
        "moe_512": moe_512,
        "moe_1024": moe_1024,
        "dense_m512": dense_shapes,
        "dense_totals": {
            "total_calls": 291,
            "sum_auto_ms": (sum_auto_ms * 100.0).round() / 100.0,
            "sum_mps_on_ms": (sum_mps_on_ms * 100.0).round() / 100.0,
            "sum_mps_off_ms": (sum_mps_off_ms * 100.0).round() / 100.0,
            "sum_best_per_shape_ms": (sum_best_per_shape_ms * 100.0).round() / 100.0,
        },
    })
}

fn bench_grouped_moe_down_parity(m_tok: usize, unique_target: usize) -> f32 {
    let (top_k, inter, out_n, e) = (8usize, 512usize, 2048usize, 256usize);
    let m_rows = m_tok * top_k;
    let (e_idx, _) = make_route_indices(m_tok, top_k, unique_target);
    let wd = synth_q4k_experts(e, out_n, inter);
    let x_data: Vec<f32> = (0..m_rows * inter)
        .map(|i| ((i as f32) * 0.017).cos())
        .collect();
    let run = |coalesced: &str| -> Vec<f32> {
        let _g = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_COALESCED", coalesced);
        let mut g = Graph::new("moe_down_parity");
        let x_in = g.input("x", Shape::new(&[m_rows, inter], DType::F32));
        let e_in = g.input("e", Shape::new(&[m_rows], DType::F32));
        let wd_p = g.param("wd", Shape::new(&[wd.len()], DType::U8));
        let down = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_in, wd_p, e_in],
            Shape::new(&[m_rows, out_n], DType::F32),
        );
        g.set_outputs(vec![down]);
        let mut sess = Session::new(Device::Metal).compile(g);
        sess.set_param_typed("wd", &wd, DType::U8);
        sess.run(&[("x", x_data.as_slice()), ("e", e_idx.as_slice())])
            .remove(0)
    };
    let ref_out = run("0");
    let opt_out = run("1");
    ref_out
        .iter()
        .zip(&opt_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--moe-parts") {
        let mut rows = Vec::new();
        for (m_tok, uniq) in [(4usize, 28usize), (8, 50), (8, 16), (32, 48), (64, 64)] {
            let mut row = bench_grouped_moe_gguf_parts(m_tok, uniq, 4, 15);
            let max_diff = bench_grouped_moe_down_parity(m_tok, uniq);
            row["down_max_diff_vs_ref"] = json!(max_diff);
            rows.push(row);
        }
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
        return;
    }
    if args.iter().any(|a| a == "--prefill") {
        println!("{}", serde_json::to_string_pretty(&run_prefill_ceiling_bench()).unwrap());
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--hold-secs") {
        let secs: f64 = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(8.0);
        println!("{}", serde_json::to_string_pretty(&run_stream_hold(secs)).unwrap());
        return;
    }

    let fmts = [
        Fmt::MlxAffine4G64,
        Fmt::Gguf(GgmlType::IQ4XS, QuantScheme::GgufIQ4XS, "GgufIQ4XS"),
        Fmt::Gguf(GgmlType::Q4K, QuantScheme::GgufQ4K, "GgufQ4K"),
        Fmt::Gguf(GgmlType::Q5K, QuantScheme::GgufQ5K, "GgufQ5K"),
        Fmt::Gguf(GgmlType::Q6K, QuantScheme::GgufQ6K, "GgufQ6K"),
        Fmt::Gguf(GgmlType::Q8_0, QuantScheme::GgufQ8_0, "GgufQ8_0"),
    ];

    let mut dense_and_head = Vec::new();
    for m in [1usize, 4, 8] {
        for (n, k) in [(4096usize, 2048usize), (6144, 2048), (512, 2048)] {
            for fmt in fmts {
                dense_and_head.push(bench_dense_format(fmt, m, k, n, true, 2, 7));
            }
        }
        // SLC-hot reference at m=4, k=2048, n=4096 for MlxAffine4 vs Q5K vs Q8_0
        if m == 4 {
            for fmt in [fmts[0], fmts[3], fmts[5]] {
                dense_and_head.push(bench_dense_format(fmt, m, 2048, 4096, false, 2, 7));
            }
        }
        // Full 248320 vocab LM head (cold single giant tensor)
        for fmt in [fmts[0], fmts[2], fmts[3], fmts[4]] {
            dense_and_head.push(bench_dense_format(fmt, m, 2048, 248320, false, 1, 5));
        }
    }

    let mut tg_sweep = Vec::new();
    for m in [1usize, 4, 8] {
        for n in [256usize, 512, 1024, 2048, 4096, 8192, 16384] {
            for fmt in [fmts[0], fmts[2], fmts[3]] {
                tg_sweep.push(bench_dense_format(fmt, m, 2048, n, true, 2, 5));
            }
        }
    }

    let mut grouped_moe = Vec::new();
    for (m_tok, uniq) in [(1usize, 8usize), (4, 28), (8, 50)] {
        grouped_moe.push(bench_grouped_moe_gguf(m_tok, uniq, 2, 7));
        grouped_moe.push(bench_grouped_moe_mlx(m_tok, uniq, 2, 7));
    }

    let grouped_moe_parts = vec![
        bench_grouped_moe_gguf_parts(4, 28, 2, 7),
        bench_grouped_moe_gguf_parts(8, 50, 2, 7),
    ];

    let hc_collapse_q6k_ab = vec![
        bench_hc_collapse_q6k(4, 2048, 40, 2, 7),
        bench_hc_collapse_q6k(8, 2048, 40, 2, 7),
    ];

    let sdpa_verify_mask3 = vec![
        bench_sdpa_verify_mask3(4, 1536, 39, 10, 2, 7),
        bench_sdpa_verify_mask3(4, 1536, 263, 10, 2, 7),
        bench_sdpa_verify_mask3(8, 1536, 263, 10, 2, 7),
    ];

    let router_sgemm_f16_ab = vec![
        bench_router_sgemm_f16_ab(4, 2048, 257, 40, 2, 7),
        bench_router_sgemm_f16_ab(8, 2048, 257, 40, 2, 7),
    ];

    let doc = json!({
        "schema": "t3213.m2u_ceiling_bench.v1",
        "dense_and_head": dense_and_head,
        "dual_die_tg_sweep": tg_sweep,
        "grouped_moe": grouped_moe,
        "grouped_moe_parts": grouped_moe_parts,
        "hc_collapse_q6k_ab": hc_collapse_q6k_ab,
        "sdpa_verify_mask3": sdpa_verify_mask3,
        "router_sgemm_f16_ab": router_sgemm_f16_ab,
    });
    println!("{}", serde_json::to_string_pretty(&doc).unwrap());
}

fn bench_hc_collapse_q6k(m: usize, d: usize, reps: usize, warmup: usize, iters: usize) -> Value {
    let (k, hc) = (256usize, 4usize);
    let mut w_bytes = Vec::with_capacity(hc * d * 210);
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
        w_bytes.extend_from_slice(&blk);
    }

    let mut g = Graph::new("ceiling_hc_collapse_q6k");
    let x_n = g.input("lo", Shape::new(&[m, k], DType::F32));
    let xn_n = g.input("xn", Shape::new(&[1, m, hc, d], DType::F32));
    let mut acc = None;
    for r in 0..reps {
        // Unique weight param per rep prevents CSE from folding identical reps.
        let w_q = g.param(format!("w_up{r}"), Shape::new(&[w_bytes.len()], DType::U8));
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
        acc = Some(match acc {
            None => mean,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, mean], Shape::new(&[1, m, d], DType::F32)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.011).sin() * 0.6).collect();
    let xn_data: Vec<f32> = (0..m * hc * d).map(|i| ((i as f32) * 0.007).cos() * 0.5).collect();

    let run_arm = |mma_flag: &str| -> (f64, f64, Vec<f32>) {
        let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");
        let _mma = rlx_ir::env::scoped("RLX_METAL_HC_COLLAPSE_MMA", mma_flag);
        let mut sess = Session::new(Device::Metal).compile(g.clone());
        for r in 0..reps {
            sess.set_param_typed(&format!("w_up{r}"), &w_bytes, DType::U8);
        }
        let mut last = Vec::new();
        for _ in 0..warmup {
            last = sess.run(&[("lo", &x_data), ("xn", &xn_data)]).remove(0);
        }
        let mut samples_s = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            last = sess.run(&[("lo", &x_data), ("xn", &xn_data)]).remove(0);
            samples_s.push(t0.elapsed().as_secs_f64());
        }
        samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_call_ms = (samples_s[samples_s.len() / 2] * 1e3) / (reps as f64);
        let min_call_ms = (samples_s[0] * 1e3) / (reps as f64);
        ((med_call_ms * 1000.0).round() / 1000.0, (min_call_ms * 1000.0).round() / 1000.0, last)
    };

    let (off_med_ms, off_min_ms, off_out) = run_arm("0");
    let (on_med_ms, on_min_ms, on_out) = run_arm("1");
    let max_diff = off_out
        .iter()
        .zip(&on_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    json!({
        "m": m,
        "d": d,
        "reps": reps,
        "mma_off_call_ms": off_med_ms,
        "mma_off_min_call_ms": off_min_ms,
        "mma_off_81calls_ms": (off_med_ms * 81.0 * 100.0).round() / 100.0,
        "mma_on_call_ms": on_med_ms,
        "mma_on_min_call_ms": on_min_ms,
        "mma_on_81calls_ms": (on_med_ms * 81.0 * 100.0).round() / 100.0,
        "max_diff": max_diff,
    })
}

fn bench_sdpa_verify_mask3(
    m: usize,
    seq_k: usize,
    live_k: usize,
    layers: usize,
    warmup: usize,
    iters: usize,
) -> Value {
    let (b, heads, kv_heads, hd) = (1usize, 16usize, 2usize, 256usize);
    let q_data: Vec<f32> = (0..b * m * heads * hd).map(|i| ((i as f32) * 0.017).sin() * 0.35).collect();
    let k_data: Vec<f32> = (0..b * seq_k * kv_heads * hd).map(|i| ((i as f32) * 0.023).cos() * 0.35).collect();
    let v_data: Vec<f32> = (0..b * seq_k * kv_heads * hd).map(|i| ((i as f32) * 0.029).sin() * 0.45).collect();
    let mut mask_data = vec![-1e9f32; b * heads * m * seq_k];
    for hi in 0..heads {
        for qi in 0..m {
            let lim = (live_k + qi).min(seq_k);
            for ki in 0..lim {
                mask_data[(hi * m + qi) * seq_k + ki] = 0.0;
            }
        }
    }
    let k_bytes = f32_bytes(&k_data);
    let v_bytes = f32_bytes(&v_data);

    let mut g = Graph::new("ceiling_sdpa_mask3");
    let qn = g.input("q", Shape::new(&[b, m, heads * hd], DType::F32));
    let mn = g.input("m", Shape::new(&[b, heads, m, seq_k], DType::F32));
    let mut acc = None;
    for l in 0..layers {
        // Unique K/V params per layer prevent CSE from folding layers together.
        let kn = g.param(format!("k{l}"), Shape::new(&[b, seq_k, kv_heads * hd], DType::F32));
        let vn = g.param(format!("v{l}"), Shape::new(&[b, seq_k, kv_heads * hd], DType::F32));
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
            Shape::new(&[b, m, heads * hd], DType::F32),
        );
        acc = Some(match acc {
            None => out,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, out], Shape::new(&[b, m, heads * hd], DType::F32)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let mut sess = Session::new(Device::Metal).compile(g);
    for l in 0..layers {
        sess.set_param_typed(&format!("k{l}"), &k_bytes, DType::F32);
        sess.set_param_typed(&format!("v{l}"), &v_bytes, DType::F32);
    }
    for _ in 0..warmup {
        let out = sess.run(&[("q", &q_data), ("m", &mask_data)]).remove(0);
        std::hint::black_box(&out);
    }
    let mut samples_s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = sess.run(&[("q", &q_data), ("m", &mask_data)]).remove(0);
        samples_s.push(t0.elapsed().as_secs_f64());
        std::hint::black_box(&out);
    }
    samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_tot_ms = samples_s[samples_s.len() / 2] * 1e3;
    let min_tot_ms = samples_s[0] * 1e3;
    json!({
        "m": m,
        "seq_k": seq_k,
        "live_k": live_k,
        "layers": layers,
        "med_total_ms": (med_tot_ms * 100.0).round() / 100.0,
        "min_total_ms": (min_tot_ms * 100.0).round() / 100.0,
        "med_call_us": ((med_tot_ms / (layers as f64)) * 1000.0 * 10.0).round() / 10.0,
    })
}

fn bench_router_sgemm_f16_ab(
    m: usize,
    k: usize,
    n: usize,
    reps: usize,
    warmup: usize,
    iters: usize,
) -> Value {
    let x_data: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
        .collect();
    // Non-F16-exact FP32 weights so BF16/F16 shadowing skips them (matches live Qwen4 router weights).
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((((i * 29 + 7) % 131) as f32 - 65.0) * 0.005) + 1.23e-5)
        .collect();
    let w_bytes = f32_bytes(&w_data);

    let mut g = Graph::new("ceiling_router_sgemm_ab");
    let x_n = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut acc = None;
    for r in 0..reps {
        let wp = g.param(format!("w{r}"), Shape::new(&[k, n], DType::F32));
        let y = g.add_node(Op::MatMul, vec![x_n, wp], Shape::new(&[m, n], DType::F32));
        acc = Some(match acc {
            None => y,
            Some(a) => g.add_node(
                Op::Binary(BinaryOp::Add),
                vec![a, y],
                Shape::new(&[m, n], DType::F32),
            ),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);

    let run_arm = |slab_flag: &str| -> (f64, f64, Vec<f32>) {
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
        let _slab = rlx_ir::env::scoped("RLX_METAL_F32W_F16_SLAB", slab_flag);
        let mut sess = Session::new(Device::Metal).compile(g.clone());
        for r in 0..reps {
            sess.set_param_typed(&format!("w{r}"), &w_bytes, DType::F32);
        }
        let mut last = Vec::new();
        for _ in 0..warmup {
            last = sess.run(&[("x", &x_data)]).remove(0);
            std::hint::black_box(&last);
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            last = sess.run(&[("x", &x_data)]).remove(0);
            samples.push(t0.elapsed().as_secs_f64());
            std::hint::black_box(&last);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (
            samples[samples.len() / 2] * 1e3,
            samples[0] * 1e3,
            last,
        )
    };

    let (off_med_ms, off_min_ms, off_out) = run_arm("0");
    let (on_med_ms, on_min_ms, on_out) = run_arm("1");
    let max_diff = off_out
        .iter()
        .zip(&on_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    json!({
        "m": m,
        "k": k,
        "n": n,
        "reps": reps,
        "slab_off_40calls_ms": (off_med_ms * 100.0).round() / 100.0,
        "slab_off_min_ms": (off_min_ms * 100.0).round() / 100.0,
        "slab_on_40calls_ms": (on_med_ms * 100.0).round() / 100.0,
        "slab_on_min_ms": (on_min_ms * 100.0).round() / 100.0,
        "max_diff": max_diff,
    })
}
