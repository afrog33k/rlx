//! Cold-DRAM GPU-native 4-bit tile packing microbenchmark (Wave 49).
//!
//! Measures cold-DRAM (>280 MiB unique weight footprint) bandwidth on Apple Silicon Metal:
//!   1. Raw `uint4` (128-bit coalesced) read bandwidth ceiling.
//!   2. `Q4_TILE32`: group size 32, FP16 scale+bias, 128-bit `uint4` coalesced lane loads
//!      (32 nibbles = 16 bytes per SIMD lane, zero LUT, zero unaligned shifts):
//!        - `m=1` dense GEMV (`k=2048, n=4096` and `k=2048, n=6144`)
//!        - `m=8` dense verify (`k=2048, n=4096`)
//!        - `m=8` grouped MoE (`256` experts, top-8, 40 unique active experts, `k=2048, n=512`)
//!   3. Exact numerical parity vs CPU FP32 reference (`max_abs_err`, `cos_sim`).
//!   4. Side-by-side cold-DRAM comparison against existing `rlx-metal` kernels
//!      (`GgufIQ4XS`, `GgufQ4K`, `MlxAffine4_g64`) via `rlx_runtime::Session`.

#![cfg(target_os = "macos")]

use half::f16;
use rlx_gguf::GgmlType;
use rlx_ir::op::BinaryOp;
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::mtl::{
    self, CompileOptions, Device, MTLResourceOptions, MTLSize,
};
use rlx_runtime::{Device as RlxDevice, Session};
use serde_json::{Value, json};
use std::ffi::c_void;
use std::time::Instant;

const Q4_TILE32_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4Group {
    uint4 nibs;     // 32 x 4-bit values (16 bytes), packed 2 nibbles/byte
    half scale;
    half bias;
};

// Raw cold-DRAM uint4 streaming read ceiling (16 B/thread, coalesced).
kernel void raw_read_uint4(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& n_vec [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid [[threads_per_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = tid; i < n_vec; i += grid) {
        acc ^= src[i];
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xdeadbeefu) {
        dst[tid & 255u] = acc;
    }
}

// Helper: dot one 16-byte Q4_TILE32 group (32 weights) with 32 floats from x.
inline float dot_q4_u4_32(uint4 q, float scale, float bias, device const float4* x4) {
    float sum = 0.0f;
    float xsum = 0.0f;
    const uint words[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (uint wi = 0; wi < 4; ++wi) {
        uint w = words[wi];
        float4 xv0 = x4[wi * 2u + 0u];
        float4 xv1 = x4[wi * 2u + 1u];
        float4 qv0 = float4(
            float((w >>  0) & 0xFu),
            float((w >>  4) & 0xFu),
            float((w >>  8) & 0xFu),
            float((w >> 12) & 0xFu)
        );
        float4 qv1 = float4(
            float((w >> 16) & 0xFu),
            float((w >> 20) & 0xFu),
            float((w >> 24) & 0xFu),
            float((w >> 28) & 0xFu)
        );
        sum += dot(qv0, xv0) + dot(qv1, xv1);
        xsum += (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
    }
    return fma(sum, scale, xsum * bias);
}

// Q4_TILE32 dense GEMV (m=1): 1 simdgroup (32 threads) handles 4 output rows at a time.
// Weight layout: [n, groups_per_row] where groups_per_row = k / 32.
// Split-plane SoA: nibs[n * g_row + g] is 16-byte coalesced uint4; sb[n * g_row + g] is half2(scale, bias).
kernel void q4t32_mv_f32(
    device const float4* x4 [[buffer(0)]],
    device const uint4* w_nibs [[buffer(1)]],
    device const half2* w_sb [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint g_row = k >> 5;
    const uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= n) return;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint r1 = min(row0 + 1u, n - 1u);
    const uint r2 = min(row0 + 2u, n - 1u);
    const uint r3 = min(row0 + 3u, n - 1u);
    device const uint4* w0 = w_nibs + row0 * g_row;
    device const uint4* w1 = w_nibs + r1 * g_row;
    device const uint4* w2 = w_nibs + r2 * g_row;
    device const uint4* w3 = w_nibs + r3 * g_row;
    device const half2* s0 = w_sb + row0 * g_row;
    device const half2* s1 = w_sb + r1 * g_row;
    device const half2* s2 = w_sb + r2 * g_row;
    device const half2* s3 = w_sb + r3 * g_row;

    for (uint g = lane; g < g_row; g += 32u) {
        device const float4* xp = x4 + g * 8u;
        float2 sb0 = float2(s0[g]);
        float2 sb1 = float2(s1[g]);
        float2 sb2 = float2(s2[g]);
        float2 sb3 = float2(s3[g]);
        acc0 += dot_q4_u4_32(w0[g], sb0.x, sb0.y, xp);
        acc1 += dot_q4_u4_32(w1[g], sb1.x, sb1.y, xp);
        acc2 += dot_q4_u4_32(w2[g], sb2.x, sb2.y, xp);
        acc3 += dot_q4_u4_32(w3[g], sb3.x, sb3.y, xp);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out[row0 + 0u] = acc0;
        if (row0 + 1u < n) out[row0 + 1u] = acc1;
        if (row0 + 2u < n) out[row0 + 2u] = acc2;
        if (row0 + 3u < n) out[row0 + 3u] = acc3;
    }
}

// Q4_TILE32 dense m=8 verify: read each 16B uint4 weight group ONCE and reuse across all 8 rows!
kernel void q4t32_mm8_f32(
    device const float4* x4 [[buffer(0)]],       // [8, k/4]
    device const uint4* w_nibs [[buffer(1)]],    // [n, k/32]
    device const half2* w_sb [[buffer(2)]],      // [n, k/32]
    device float* out [[buffer(3)]],             // [8, n]
    constant uint& k [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint g_row = k >> 5;
    const uint x_stride4 = k >> 2;
    const uint row = tgid * 8u + sg;
    if (row >= n) return;

    device const uint4* wr = w_nibs + row * g_row;
    device const half2* sr = w_sb + row * g_row;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane; g < g_row; g += 32u) {
        uint4 q = wr[g];
        float2 sb = float2(sr[g]);
        float sc = sb.x;
        float bi = sb.y;
        const uint words[4] = {q.x, q.y, q.z, q.w};
        float4 qv[8];
        #pragma unroll
        for (uint wi = 0; wi < 4; ++wi) {
            uint w = words[wi];
            qv[wi * 2u + 0u] = float4(
                float((w >>  0) & 0xFu), float((w >>  4) & 0xFu),
                float((w >>  8) & 0xFu), float((w >> 12) & 0xFu)
            );
            qv[wi * 2u + 1u] = float4(
                float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)
            );
        }
        #pragma unroll
        for (uint m = 0; m < 8; ++m) {
            device const float4* xp = x4 + m * x_stride4 + g * 8u;
            float s = 0.0f, xs = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                float4 xv = xp[j];
                s += dot(qv[j], xv);
                xs += xv.x + xv.y + xv.z + xv.w;
            }
            acc[m] += fma(s, sc, xs * bi);
        }
    }
    #pragma unroll
    for (uint m = 0; m < 8; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0u) out[m * n + row] = v;
    }
}

// Q4_TILE32 grouped MoE verify: one weight load per active unique expert reused across its routed tokens.
// `active_experts[a]` lists unique expert id; `token_offsets[a..a+1]` gives flat routed token indices.
kernel void q4t32_grouped_moe_f32(
    device const float4* x4 [[buffer(0)]],            // [m_tok, k/4]
    device const uint4* w_nibs [[buffer(1)]],         // [num_experts, n, k/32]
    device const half2* w_sb [[buffer(2)]],           // [num_experts, n, k/32]
    device const uint* active_experts [[buffer(3)]],  // [n_active]
    device const uint* tok_offsets [[buffer(4)]],     // [n_active + 1]
    device const uint* tok_indices [[buffer(5)]],     // [total_pairs] (token index in 0..m_tok)
    device float* out [[buffer(6)]],                  // [total_pairs, n]
    constant uint& k [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint a = tgid.y;
    const uint e = active_experts[a];
    const uint row = tgid.x * 8u + sg;
    if (row >= n) return;
    const uint p0 = tok_offsets[a];
    const uint p1 = tok_offsets[a + 1u];
    const uint g_row = k >> 5;
    const uint x_stride4 = k >> 2;
    const ulong exp_base = (ulong)e * (ulong)n * (ulong)g_row + (ulong)row * (ulong)g_row;
    device const uint4* wr = w_nibs + exp_base;
    device const half2* sr = w_sb + exp_base;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint cnt = min(p1 - p0, 8u);
    uint t_idx[8];
    for (uint i = 0; i < cnt; ++i) t_idx[i] = tok_indices[p0 + i];

    for (uint g = lane; g < g_row; g += 32u) {
        uint4 q = wr[g];
        float2 sb = float2(sr[g]);
        float sc = sb.x;
        float bi = sb.y;
        const uint words[4] = {q.x, q.y, q.z, q.w};
        float4 qv[8];
        #pragma unroll
        for (uint wi = 0; wi < 4; ++wi) {
            uint w = words[wi];
            qv[wi * 2u + 0u] = float4(
                float((w >>  0) & 0xFu), float((w >>  4) & 0xFu),
                float((w >>  8) & 0xFu), float((w >> 12) & 0xFu)
            );
            qv[wi * 2u + 1u] = float4(
                float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)
            );
        }
        for (uint i = 0; i < cnt; ++i) {
            device const float4* xp = x4 + t_idx[i] * x_stride4 + g * 8u;
            float s = 0.0f, xs = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                float4 xv = xp[j];
                s += dot(qv[j], xv);
                xs += xv.x + xv.y + xv.z + xv.w;
            }
            acc[i] += fma(s, sc, xs * bi);
        }
    }
    for (uint i = 0; i < cnt; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0u) out[(p0 + i) * n + row] = v;
    }
}
"#;

fn pack_q4_tile32(w: &[f32], n_rows: usize, k: usize) -> (Vec<[u32; 4]>, Vec<[u16; 2]>) {
    assert_eq!(k % 32, 0);
    let g_row = k / 32;
    let total_groups = n_rows * g_row;
    let mut nibs = vec![[0u32; 4]; total_groups];
    let mut sb = vec![[0u16; 2]; total_groups];
    for g in 0..total_groups {
        let slice = &w[g * 32..(g + 1) * 32];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in slice {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let scale = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let sc_h = f16::from_f32(scale);
        let bi_h = f16::from_f32(mn);
        sb[g] = [sc_h.to_bits(), bi_h.to_bits()];
        let mut words = [0u32; 4];
        for i in 0..32 {
            let q = ((slice[i] - mn) * inv).round().clamp(0.0, 15.0) as u32;
            words[i / 8] |= q << ((i % 8) * 4);
        }
        nibs[g] = words;
    }
    (nibs, sb)
}

fn dequant_q4_tile32_ref(nibs: &[[u32; 4]], sb: &[[u16; 2]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(nibs.len() * 32);
    for (q, s) in nibs.iter().zip(sb.iter()) {
        let sc = f16::from_bits(s[0]).to_f32();
        let bi = f16::from_bits(s[1]).to_f32();
        for &word in q {
            for i in 0..8 {
                let v = ((word >> (i * 4)) & 0xF) as f32;
                out.push(v * sc + bi);
            }
        }
    }
    out
}

fn parity(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len());
    let mut max_err = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        let e = (g - w).abs();
        if e > max_err {
            max_err = e;
        }
        dot += g as f64 * w as f64;
        na += g as f64 * g as f64;
        nb += w as f64 * w as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    (max_err, cos)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bench_rlx_dense(
    label: &str,
    scheme: QuantScheme,
    ggml: Option<GgmlType>,
    m: usize,
    k: usize,
    n: usize,
    warmup: usize,
) -> Value {
    let (w_bytes, sc_bytes, bi_bytes, bytes_per_op) = match ggml {
        Some(gt) => {
            let w: Vec<f32> = (0..n * k)
                .map(|i| (((i * 29 + 13) % 247) as f32 - 123.0) * 0.004)
                .collect();
            let wb = rlx_gguf::quantize(&w, gt).expect("quantize gguf");
            let tot = wb.len();
            (wb, Vec::new(), Vec::new(), tot)
        }
        None => {
            let gs = 64usize;
            let ng = k / gs;
            let mut wb = vec![0u8; n * ng * (gs / 2)];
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
    };
    let min_cold = 280usize * 1024 * 1024;
    let n_unique = min_cold.div_ceil(bytes_per_op).clamp(16, 72);
    let mut g = Graph::new(format!("q4_cmp_{label}_m{m}"));
    let x_n = g.input("x", Shape::new(&[m, k], DType::F32));
    let mut acc = None;
    for r in 0..n_unique {
        let wp = g.param(format!("w{r}"), Shape::new(&[n, k], DType::U8));
        let y = match ggml {
            Some(_) => g.add_node(
                Op::DequantMatMul { scheme },
                vec![x_n, wp],
                Shape::new(&[m, n], DType::F32),
            ),
            None => {
                let sp = g.param(format!("s{r}"), Shape::new(&[n, k / 64], DType::F32));
                let bp = g.param(format!("b{r}"), Shape::new(&[n, k / 64], DType::F32));
                g.add_node(
                    Op::DequantMatMul { scheme },
                    vec![x_n, wp, sp, bp],
                    Shape::new(&[m, n], DType::F32),
                )
            }
        };
        acc = Some(match acc {
            None => y,
            Some(a) => g.add_node(Op::Binary(BinaryOp::Add), vec![a, y], Shape::new(&[m, n], DType::F32)),
        });
    }
    g.set_outputs(vec![acc.unwrap()]);
    let mut sess = Session::new(RlxDevice::Metal).compile(g);
    for r in 0..n_unique {
        sess.set_param_typed(&format!("w{r}"), &w_bytes, DType::U8);
        if ggml.is_none() {
            sess.set_param_typed(&format!("s{r}"), &sc_bytes, DType::F32);
            sess.set_param_typed(&format!("b{r}"), &bi_bytes, DType::F32);
        }
    }
    let x_data: Vec<f32> = (0..m * k).map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01).collect();
    for _ in 0..warmup {
        let out = sess.run(&[("x", &x_data)]).remove(0);
        std::hint::black_box(&out);
    }
    let mut times = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        let out = sess.run(&[("x", &x_data)]).remove(0);
        times.push(t0.elapsed().as_secs_f64());
        std::hint::black_box(&out);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let total_bytes = (bytes_per_op as f64) * (n_unique as f64);
    let med_s = times[times.len() / 2];
    let gbs = total_bytes / (med_s * 1e9);
    json!({
        "format": label,
        "m": m, "k": k, "n": n,
        "n_unique": n_unique,
        "footprint_mib": ((total_bytes / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "med_op_ms": ((med_s / n_unique as f64) * 1e3 * 1000.0).round() / 1000.0,
        "med_gb_s": (gbs * 10.0).round() / 10.0,
    })
}

fn main() {
    mtl::autoreleasepool(|| {
        let device = Device::system_default().expect("no Metal device");
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        let lib = device
            .new_library_with_source(Q4_TILE32_MSL, &opts)
            .expect("MSL compile failed");
        let pipe_raw = device
            .new_compute_pipeline_state_with_function(&lib.get_function("raw_read_uint4", None).unwrap())
            .unwrap();
        let pipe_mv = device
            .new_compute_pipeline_state_with_function(&lib.get_function("q4t32_mv_f32", None).unwrap())
            .unwrap();
        let pipe_mm8 = device
            .new_compute_pipeline_state_with_function(&lib.get_function("q4t32_mm8_f32", None).unwrap())
            .unwrap();
        let pipe_moe = device
            .new_compute_pipeline_state_with_function(&lib.get_function("q4t32_grouped_moe_f32", None).unwrap())
            .unwrap();

        let dev_name = device.name();
        let storage = MTLResourceOptions::StorageModeShared;

        // 1. Raw uint4 cold-DRAM read ceiling (512 MiB).
        let raw_bytes: usize = 512 * 1024 * 1024;
        let n_vec = (raw_bytes / 16) as u32;
        let raw_src = device.new_buffer(raw_bytes as u64, storage);
        let raw_dst = device.new_buffer(4096, storage);
        unsafe {
            let p = raw_src.contents() as *mut u32;
            for i in (0..(raw_bytes / 4)).step_by(64) {
                *p.add(i) = (i as u32).wrapping_mul(2654435761);
            }
        }
        let mut raw_samples = Vec::new();
        for rep in 0..9 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe_raw);
            enc.set_buffer(0, Some(&raw_src), 0);
            enc.set_buffer(1, Some(&raw_dst), 0);
            enc.set_bytes(2, 4, &n_vec as *const _ as *const c_void);
            let grid_tg = 1024u64;
            enc.dispatch_thread_groups(MTLSize::new(grid_tg, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            let dt = t0.elapsed().as_secs_f64();
            if rep >= 2 {
                raw_samples.push(dt);
            }
        }
        raw_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let raw_gb_s = (raw_bytes as f64) / (raw_samples[raw_samples.len() / 2] * 1e9);

        // Helper for Q4_TILE32 dense parity + cold-DRAM (>280 MiB).
        let run_q4t32_dense = |m: usize, k: usize, n: usize| -> Value {
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| (((i * 29 + 13) % 247) as f32 - 123.0) * 0.004)
                .collect();
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
                .collect();
            let (nibs, sb) = pack_q4_tile32(&w_f32, n, k);
            let w_ref = dequant_q4_tile32_ref(&nibs, &sb);
            let mut y_ref = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut s = 0.0f32;
                    for ki in 0..k {
                        s += x_f32[mi * k + ki] * w_ref[ni * k + ki];
                    }
                    y_ref[mi * n + ni] = s;
                }
            }
            let bytes_nibs = nibs.len() * 16;
            let bytes_sb = sb.len() * 4;
            let bytes_per_op = bytes_nibs + bytes_sb;
            let n_unique = (280usize * 1024 * 1024).div_ceil(bytes_per_op).clamp(8, 72);

            let x_buf = device.new_buffer_with_data(x_f32.as_ptr() as *const c_void, (x_f32.len() * 4) as u64, storage);
            let out_buf = device.new_buffer((m * n * 4) as u64, storage);
            let nib_bufs: Vec<_> = (0..n_unique)
                .map(|_| device.new_buffer_with_data(nibs.as_ptr() as *const c_void, bytes_nibs as u64, storage))
                .collect();
            let sb_bufs: Vec<_> = (0..n_unique)
                .map(|_| device.new_buffer_with_data(sb.as_ptr() as *const c_void, bytes_sb as u64, storage))
                .collect();
            let k_u = k as u32;
            let n_u = n as u32;
            let pipe = if m == 1 { &pipe_mv } else { &pipe_mm8 };
            let tg_x = if m == 1 {
                (n as u64).div_ceil(16)
            } else {
                (n as u64).div_ceil(8)
            };
            let tg_threads = if m == 1 { 128u64 } else { 256u64 };

            // Parity check on slot 0.
            let cb0 = queue.new_command_buffer();
            let e0 = cb0.new_compute_command_encoder();
            e0.set_compute_pipeline_state(pipe);
            e0.set_buffer(0, Some(&x_buf), 0);
            e0.set_buffer(1, Some(&nib_bufs[0]), 0);
            e0.set_buffer(2, Some(&sb_bufs[0]), 0);
            e0.set_buffer(3, Some(&out_buf), 0);
            e0.set_bytes(4, 4, &k_u as *const _ as *const c_void);
            e0.set_bytes(5, 4, &n_u as *const _ as *const c_void);
            e0.dispatch_thread_groups(MTLSize::new(tg_x, 1, 1), MTLSize::new(tg_threads, 1, 1));
            e0.end_encoding();
            cb0.commit();
            cb0.wait_until_completed();
            let got = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, m * n) };
            let (max_err, cos) = parity(got, &y_ref);

            // Cold-DRAM sweep over all unique matrices in one command buffer.
            let mut times = Vec::new();
            for rep in 0..9 {
                let cb = queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pipe);
                enc.set_buffer(0, Some(&x_buf), 0);
                enc.set_buffer(3, Some(&out_buf), 0);
                enc.set_bytes(4, 4, &k_u as *const _ as *const c_void);
                enc.set_bytes(5, 4, &n_u as *const _ as *const c_void);
                for u in 0..n_unique {
                    enc.set_buffer(1, Some(&nib_bufs[u]), 0);
                    enc.set_buffer(2, Some(&sb_bufs[u]), 0);
                    enc.dispatch_thread_groups(MTLSize::new(tg_x, 1, 1), MTLSize::new(tg_threads, 1, 1));
                }
                enc.end_encoding();
                let t0 = Instant::now();
                cb.commit();
                cb.wait_until_completed();
                let dt = t0.elapsed().as_secs_f64();
                if rep >= 2 {
                    times.push(dt);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let total_bytes = (bytes_per_op as f64) * (n_unique as f64);
            let med_s = times[times.len() / 2];
            let gbs = total_bytes / (med_s * 1e9);
            json!({
                "format": "Q4_TILE32",
                "m": m, "k": k, "n": n,
                "n_unique": n_unique,
                "footprint_mib": ((total_bytes / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
                "med_op_ms": ((med_s / n_unique as f64) * 1e3 * 1000.0).round() / 1000.0,
                "med_gb_s": (gbs * 10.0).round() / 10.0,
                "pct_of_raw_read": ((gbs / raw_gb_s) * 1000.0).round() / 10.0,
                "max_abs_err": max_err,
                "cos_sim": cos,
            })
        };

        // Grouped MoE verify: 256 experts, top-8, 40 unique active experts, k=2048, n=512 (3 layers cold DRAM ~300 MiB).
        let (num_exp, m_tok, n_active, k_moe, n_moe) = (256usize, 8usize, 40usize, 2048usize, 512usize);
        let g_row_moe = k_moe / 32;
        let exp_bytes_nibs = n_moe * g_row_moe * 16;
        let exp_bytes_sb = n_moe * g_row_moe * 4;
        let mut w_one_exp_f32 = vec![0.0f32; n_moe * k_moe];
        for (i, v) in w_one_exp_f32.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 241) as f32 - 120.0) * 0.004;
        }
        let (nibs_e, sb_e) = pack_q4_tile32(&w_one_exp_f32, n_moe, k_moe);
        // Allocate full 256-expert slab (144 MiB) x 3 layers (~432 MiB cold DRAM).
        let n_layers_moe = 3usize;
        let layer_nibs_bytes = num_exp * exp_bytes_nibs;
        let layer_sb_bytes = num_exp * exp_bytes_sb;
        let moe_nibs_bufs: Vec<_> = (0..n_layers_moe)
            .map(|_| {
                let b = device.new_buffer(layer_nibs_bytes as u64, storage);
                unsafe {
                    let dst = b.contents() as *mut u8;
                    for e in 0..num_exp {
                        std::ptr::copy_nonoverlapping(
                            nibs_e.as_ptr() as *const u8,
                            dst.add(e * exp_bytes_nibs),
                            exp_bytes_nibs,
                        );
                    }
                }
                b
            })
            .collect();
        let moe_sb_bufs: Vec<_> = (0..n_layers_moe)
            .map(|_| {
                let b = device.new_buffer(layer_sb_bytes as u64, storage);
                unsafe {
                    let dst = b.contents() as *mut u8;
                    for e in 0..num_exp {
                        std::ptr::copy_nonoverlapping(
                            sb_e.as_ptr() as *const u8,
                            dst.add(e * exp_bytes_sb),
                            exp_bytes_sb,
                        );
                    }
                }
                b
            })
            .collect();
        let x_moe: Vec<f32> = (0..m_tok * k_moe)
            .map(|i| (((i * 19 + 3) % 89) as f32 - 44.0) * 0.01)
            .collect();
        // 40 active experts spanning 0..255 with stride 6, 64 total pairs (8 tokens * top-8).
        let active_exp: Vec<u32> = (0..n_active).map(|a| ((a * 6 + 3) % num_exp) as u32).collect();
        let mut tok_offsets = Vec::with_capacity(n_active + 1);
        let mut tok_indices = Vec::new();
        tok_offsets.push(0u32);
        for a in 0..n_active {
            let cnt = if a < 24 { 2usize } else { 1usize };
            for c in 0..cnt {
                tok_indices.push(((a + c) % m_tok) as u32);
            }
            tok_offsets.push(tok_indices.len() as u32);
        }
        let total_pairs = tok_indices.len();
        let x_moe_buf = device.new_buffer_with_data(x_moe.as_ptr() as *const c_void, (x_moe.len() * 4) as u64, storage);
        let act_buf = device.new_buffer_with_data(active_exp.as_ptr() as *const c_void, (active_exp.len() * 4) as u64, storage);
        let off_buf = device.new_buffer_with_data(tok_offsets.as_ptr() as *const c_void, (tok_offsets.len() * 4) as u64, storage);
        let idx_buf = device.new_buffer_with_data(tok_indices.as_ptr() as *const c_void, (tok_indices.len() * 4) as u64, storage);
        let out_moe_buf = device.new_buffer((total_pairs * n_moe * 4) as u64, storage);
        let k_moe_u = k_moe as u32;
        let n_moe_u = n_moe as u32;
        let mut moe_times = Vec::new();
        for rep in 0..9 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe_moe);
            enc.set_buffer(0, Some(&x_moe_buf), 0);
            enc.set_buffer(3, Some(&act_buf), 0);
            enc.set_buffer(4, Some(&off_buf), 0);
            enc.set_buffer(5, Some(&idx_buf), 0);
            enc.set_buffer(6, Some(&out_moe_buf), 0);
            enc.set_bytes(7, 4, &k_moe_u as *const _ as *const c_void);
            enc.set_bytes(8, 4, &n_moe_u as *const _ as *const c_void);
            for l in 0..n_layers_moe {
                enc.set_buffer(1, Some(&moe_nibs_bufs[l]), 0);
                enc.set_buffer(2, Some(&moe_sb_bufs[l]), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new((n_moe as u64).div_ceil(8), n_active as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            let dt = t0.elapsed().as_secs_f64();
            if rep >= 2 {
                moe_times.push(dt);
            }
        }
        moe_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let moe_read_bytes = (n_layers_moe * n_active * (exp_bytes_nibs + exp_bytes_sb)) as f64;
        let moe_med_s = moe_times[moe_times.len() / 2];
        let moe_gb_s = moe_read_bytes / (moe_med_s * 1e9);

        // MoE parity check against dequantized reference on pair 0.
        let w_moe_ref = dequant_q4_tile32_ref(&nibs_e, &sb_e);
        let mut y_moe_ref = vec![0.0f32; n_moe];
        let t0_idx = tok_indices[0] as usize;
        for ni in 0..n_moe {
            let mut s = 0.0f32;
            for ki in 0..k_moe {
                s += x_moe[t0_idx * k_moe + ki] * w_moe_ref[ni * k_moe + ki];
            }
            y_moe_ref[ni] = s;
        }
        let got_moe0 = unsafe { std::slice::from_raw_parts(out_moe_buf.contents() as *const f32, n_moe) };
        let (moe_err, moe_cos) = parity(got_moe0, &y_moe_ref);

        let q4_res = vec![
            run_q4t32_dense(1, 2048, 4096),
            run_q4t32_dense(1, 2048, 6144),
            run_q4t32_dense(8, 2048, 4096),
        ];
        let moe_res = json!({
            "format": "Q4_TILE32_grouped_moe",
            "experts": num_exp,
            "active_experts": n_active,
            "m_tok": m_tok,
            "pairs": total_pairs,
            "k": k_moe,
            "n": n_moe,
            "layers": n_layers_moe,
            "active_read_mib": ((moe_read_bytes / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
            "med_layer_ms": ((moe_med_s / n_layers_moe as f64) * 1e3 * 1000.0).round() / 1000.0,
            "med_gb_s": (moe_gb_s * 10.0).round() / 10.0,
            "pct_of_raw_read": ((moe_gb_s / raw_gb_s) * 1000.0).round() / 10.0,
            "pair0_max_abs_err": moe_err,
            "pair0_cos_sim": moe_cos,
        });

        // Existing rlx-metal baseline comparison.
        let rlx_baselines = vec![
            bench_rlx_dense("GgufIQ4XS", QuantScheme::GgufIQ4XS, Some(GgmlType::IQ4XS), 1, 2048, 4096, 2),
            bench_rlx_dense("GgufQ4K", QuantScheme::GgufQ4K, Some(GgmlType::Q4K), 1, 2048, 4096, 2),
            bench_rlx_dense(
                "MlxAffine4_g64",
                QuantScheme::MlxAffine { bits: 4, group_size: 64 },
                None,
                1, 2048, 4096, 2,
            ),
            bench_rlx_dense("GgufIQ4XS", QuantScheme::GgufIQ4XS, Some(GgmlType::IQ4XS), 8, 2048, 4096, 2),
            bench_rlx_dense("GgufQ4K", QuantScheme::GgufQ4K, Some(GgmlType::Q4K), 8, 2048, 4096, 2),
            bench_rlx_dense(
                "MlxAffine4_g64",
                QuantScheme::MlxAffine { bits: 4, group_size: 64 },
                None,
                8, 2048, 4096, 2,
            ),
        ];

        let report = json!({
            "device": dev_name,
            "raw_uint4_cold_dram_gb_s": (raw_gb_s * 10.0).round() / 10.0,
            "q4_tile32_dense": q4_res,
            "q4_tile32_moe": moe_res,
            "rlx_metal_baselines": rlx_baselines,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    });
}
