// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
// RLX — LLaDA2 group-limited gate on Metal (raw GPU + ICB, CPU host fallback).

use crate::mtl::{CompileOptions, ComputePipelineDescriptor, ComputePipelineState, MTLSize};
use crate::op_registry::{
    MetalGpuDispatch, MetalGpuKernel, MetalIcbDispatch, MetalKernel, register_metal_gpu_kernel,
    register_metal_kernel,
};
use rlx_ir::Shape;
use std::sync::{Arc, OnceLock};

pub const OP_NAME: &str = "llada2.group_limited_gate";

#[repr(C)]
#[derive(Clone, Copy)]
struct Llada2GateParams {
    sig_off: u64,
    route_off: u64,
    out_off: u64,
    rows: u32,
    num_experts: u32,
    n_group: u32,
    topk_group: u32,
    top_k: u32,
    routed_scaling: f32,
    apply_softmax: u32,
    spec_budget: u32,
}

fn resolve_spec_budget(rows: u32, a: &ParsedGateAttrs) -> u32 {
    if a.n_group != 1 || a.topk_group != 1 || a.num_experts > 256 || rows <= 1 || rows > 8 {
        return 0;
    }
    let raw = match rlx_ir::env::var("RLX_MOE_SPEC_BUDGET") {
        Some(v) => v,
        None => return 0,
    };
    let Ok(b) = raw.trim().parse::<u32>() else {
        return 0;
    };
    if b == 0 || b >= a.num_experts {
        return 0;
    }
    b.max(a.top_k).min(a.num_experts)
}

#[derive(Clone, Copy)]
struct ParsedGateAttrs {
    n_group: u32,
    topk_group: u32,
    top_k: u32,
    routed_scaling: f32,
    num_experts: u32,
    apply_softmax: bool,
}

impl ParsedGateAttrs {
    fn from_bytes(attrs: &[u8]) -> Self {
        let apply_softmax = attrs.get(20).copied().unwrap_or(0) != 0;
        if attrs.len() >= 20 {
            Self {
                n_group: u32::from_le_bytes(attrs[0..4].try_into().unwrap()),
                topk_group: u32::from_le_bytes(attrs[4..8].try_into().unwrap()),
                top_k: u32::from_le_bytes(attrs[8..12].try_into().unwrap()),
                routed_scaling: f32::from_le_bytes(attrs[12..16].try_into().unwrap()),
                num_experts: u32::from_le_bytes(attrs[16..20].try_into().unwrap()),
                apply_softmax,
            }
        } else {
            Self {
                n_group: 8,
                topk_group: 4,
                top_k: 8,
                routed_scaling: 2.5,
                num_experts: 256,
                apply_softmax,
            }
        }
    }

    fn validate_gpu(&self) -> Result<(), String> {
        if self.num_experts == 0 || self.num_experts > 512 {
            return Err(format!(
                "llada2_gate GPU: num_experts {} outside 1..=512",
                self.num_experts
            ));
        }
        if self.n_group == 0 || self.n_group > 512 || !self.num_experts.is_multiple_of(self.n_group)
        {
            return Err(format!(
                "llada2_gate GPU: invalid n_group {} for num_experts {}",
                self.n_group, self.num_experts
            ));
        }
        if self.top_k > 64 || self.top_k > self.num_experts {
            return Err(format!(
                "llada2_gate GPU: top_k {} outside 0..=min(64, num_experts)",
                self.top_k
            ));
        }
        Ok(())
    }
}

const MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Llada2GateParams {
    ulong sig_off;
    ulong route_off;
    ulong out_off;
    uint rows;
    uint num_experts;
    uint n_group;
    uint topk_group;
    uint top_k;
    float routed_scaling;
    uint apply_softmax;
    uint spec_budget;
};

kernel void llada2_group_limited_gate(
    device const char* sig_buf      [[buffer(0)]],
    device const char* route_buf    [[buffer(1)]],
    device char*       out_buf      [[buffer(2)]],
    constant Llada2GateParams& p    [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.rows) return;
    uint num_experts = p.num_experts;
    uint n_group = p.n_group;
    uint topk_group = p.topk_group;
    uint top_k = p.top_k;

    device const float* sig_ptr = (device const float*)(sig_buf + p.sig_off) + ulong(t) * num_experts;
    device const float* route_ptr = (device const float*)(route_buf + p.route_off) + ulong(t) * num_experts;
    device float* out_ptr = (device float*)(out_buf + p.out_off) + ulong(t) * (top_k * 2u);
    threadgroup float tg_picked_sig[64];

    if (n_group == 1u && topk_group == 1u && num_experts <= 256u) {
        threadgroup uint tg_picked[64];
        float rv[8];
        uint n_slots = (num_experts - tid + 31u) / 32u;
        if (tid >= num_experts) n_slots = 0u;
        if (p.apply_softmax != 0u) {
            float lmax = as_type<float>(0xff800000u);
            for (uint s = 0u; s < n_slots; ++s) {
                uint e = tid + 32u * s;
                float x = sig_ptr[e];
                rv[s] = x;
                lmax = max(lmax, x);
            }
            float gmax = simd_max(lmax);
            float lsum = 0.0f;
            for (uint s = 0u; s < n_slots; ++s) {
                float ex = exp(rv[s] - gmax);
                rv[s] = ex;
                lsum += ex;
            }
            float inv_sum = 1.0f / simd_sum(lsum);
            for (uint s = 0u; s < n_slots; ++s) {
                rv[s] *= inv_sum;
            }
        } else {
            for (uint s = 0u; s < 8u; ++s) {
                uint e = tid + 32u * s;
                rv[s] = (e < num_experts) ? route_ptr[e] : as_type<float>(0xff800000u);
            }
        }
        for (uint ki = 0u; ki < top_k; ++ki) {
            float bv = as_type<float>(0xff800000u);
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < n_slots; ++s) {
                float v = rv[s];
                uint e = tid + 32u * s;
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
                float v2 = simd_shuffle_down(bv, sh);
                uint i2 = simd_shuffle_down(bi, sh);
                if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                    bv = v2;
                    bi = i2;
                }
            }
            float best_v = simd_broadcast(bv, 0u);
            uint best_i = simd_broadcast(bi, 0u);
            if (best_i < num_experts) {
                if (tid == 0u) {
                    tg_picked[ki] = best_i;
                    tg_picked_sig[ki] = (p.apply_softmax != 0u) ? best_v : sig_ptr[best_i];
                }
                for (uint s = 0u; s < n_slots; ++s) {
                    if (tid + 32u * s == best_i) {
                        rv[s] = as_type<float>(0xff800000u);
                    }
                }
            }
        }
        if (tid == 0u) {
            float sum = 0.0f;
            for (uint ki = 0u; ki < top_k; ++ki) sum += tg_picked_sig[ki];
            float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
            for (uint ki = 0u; ki < top_k; ++ki) {
                out_ptr[ki] = float(tg_picked[ki]);
                out_ptr[top_k + ki] = tg_picked_sig[ki] * norm * p.routed_scaling;
            }
        }
        return;
    }

    uint epg = num_experts / n_group;

    threadgroup float s_route[512];
    threadgroup float s_gscore[512];
    threadgroup uchar s_gsel[512];
    threadgroup uchar s_esel[512];
    threadgroup uint  s_picked[64];

    for (uint i = tid; i < num_experts; i += 32u) {
        s_route[i] = route_ptr[i];
        s_esel[i] = 0u;
    }
    for (uint g = tid; g < n_group; g += 32u) {
        s_gsel[g] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = tid; g < n_group; g += 32u) {
        uint base = g * epg;
        float t0 = as_type<float>(0xff800000u);
        float t1 = as_type<float>(0xff800000u);
        for (uint j = 0u; j < epg; ++j) {
            float v = s_route[base + j];
            if (v > t0) {
                t1 = t0;
                t0 = v;
            } else if (v > t1) {
                t1 = v;
            }
        }
        s_gscore[g] = t0 + t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint k = 0u; k < topk_group; ++k) {
            bool has = false;
            float best_v = 0.0f;
            uint best_g = 0u;
            for (uint g = 0u; g < n_group; ++g) {
                if (s_gsel[g] == 0u) {
                    float v = s_gscore[g];
                    if (!has || v > best_v) {
                        has = true;
                        best_v = v;
                        best_g = g;
                    }
                }
            }
            if (has) {
                s_gsel[best_g] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ki = 0u; ki < top_k; ++ki) {
        float bv = as_type<float>(0xff800000u);
        uint bi = 0xFFFFFFFFu;
        for (uint i = tid; i < num_experts; i += 32u) {
            if (s_gsel[i / epg] != 0u && s_esel[i] == 0u) {
                float v = s_route[i];
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        #pragma unroll
        for (ushort s = 16u; s > 0u; s >>= 1u) {
            float v2 = simd_shuffle_down(bv, s);
            uint i2 = simd_shuffle_down(bi, s);
            if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                bv = v2;
                bi = i2;
            }
        }
        if (tid == 0u && bi < num_experts) {
            s_picked[ki] = bi;
            s_esel[bi] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (uint ki = 0u; ki < top_k; ++ki) {
            float sv = sig_ptr[s_picked[ki]];
            tg_picked_sig[ki] = sv;
            sum += sv;
        }
        float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
        for (uint ki = 0u; ki < top_k; ++ki) {
            out_ptr[ki] = float(s_picked[ki]);
            out_ptr[top_k + ki] = tg_picked_sig[ki] * norm * p.routed_scaling;
        }
    }
}

kernel void llada2_group_limited_gate_spec(
    device const char* sig_buf      [[buffer(0)]],
    device const char* route_buf    [[buffer(1)]],
    device char*       out_buf      [[buffer(2)]],
    constant Llada2GateParams& p    [[buffer(3)]],
    ushort sgid                     [[simdgroup_index_in_threadgroup]],
    ushort tid                      [[thread_index_in_simdgroup]]
) {
    const uint rows = min(p.rows, 8u);
    const uint num_experts = min(p.num_experts, 256u);
    const uint top_k = min(p.top_k, 64u);
    const uint row_idx = uint(sgid);

    threadgroup float s_probs[8][256];
    threadgroup float s_agg[256];
    threadgroup uchar s_keep[256];
    threadgroup uint  tg_picked[8][64];
    threadgroup float tg_picked_sig[8][64];

    const uint n_slots = (tid < num_experts) ? ((num_experts - tid + 31u) / 32u) : 0u;
    float rv[8];

    if (row_idx < rows) {
        device const float* sig_ptr = (device const float*)(sig_buf + p.sig_off) + ulong(row_idx) * num_experts;
        device const float* route_ptr = (device const float*)(route_buf + p.route_off) + ulong(row_idx) * num_experts;
        if (p.apply_softmax != 0u) {
            float lmax = as_type<float>(0xff800000u);
            for (uint s = 0u; s < n_slots; ++s) {
                uint e = tid + 32u * s;
                float x = sig_ptr[e];
                rv[s] = x;
                lmax = max(lmax, x);
            }
            float gmax = simd_max(lmax);
            float lsum = 0.0f;
            for (uint s = 0u; s < n_slots; ++s) {
                float ex = exp(rv[s] - gmax);
                rv[s] = ex;
                lsum += ex;
            }
            float inv_sum = 1.0f / simd_sum(lsum);
            for (uint s = 0u; s < n_slots; ++s) {
                uint e = tid + 32u * s;
                float pr = rv[s] * inv_sum;
                rv[s] = pr;
                s_probs[row_idx][e] = pr;
            }
        } else {
            for (uint s = 0u; s < n_slots; ++s) {
                uint e = tid + 32u * s;
                float pr = route_ptr[e];
                rv[s] = pr;
                s_probs[row_idx][e] = pr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_t = uint(sgid) * 32u + uint(tid);
    if (g_t < num_experts) {
        float agg = 0.0f;
        for (uint r = 0u; r < rows; ++r) {
            agg += s_probs[r][g_t];
        }
        s_agg[g_t] = agg;
        s_keep[g_t] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_idx == 0u) {
        // Keep row 0's unconstrained top_k exact so position 0 never drifts from AR.
        float r0v[8];
        for (uint s = 0u; s < n_slots; ++s) {
            r0v[s] = s_probs[0][tid + 32u * s];
        }
        uint kept = 0u;
        for (uint ki = 0u; ki < top_k; ++ki) {
            float bv = as_type<float>(0xff800000u);
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < n_slots; ++s) {
                float v = r0v[s];
                uint e = tid + 32u * s;
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
                float v2 = simd_shuffle_down(bv, sh);
                uint i2 = simd_shuffle_down(bi, sh);
                if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                    bv = v2;
                    bi = i2;
                }
            }
            uint best_i = simd_broadcast(bi, 0u);
            if (best_i < num_experts) {
                if (tid == 0u) {
                    s_keep[best_i] = 1u;
                    kept += 1u;
                }
                for (uint s = 0u; s < n_slots; ++s) {
                    if (tid + 32u * s == best_i) {
                        r0v[s] = as_type<float>(0xff800000u);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint budget = min(p.spec_budget, num_experts);
        uint rem = (budget > top_k) ? (budget - top_k) : 0u;
        float av[8];
        for (uint s = 0u; s < n_slots; ++s) {
            uint e = tid + 32u * s;
            av[s] = (s_keep[e] == 0u) ? s_agg[e] : as_type<float>(0xff800000u);
        }
        for (uint bi_step = 0u; bi_step < rem; ++bi_step) {
            float bv = as_type<float>(0xff800000u);
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < n_slots; ++s) {
                float v = av[s];
                uint e = tid + 32u * s;
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
                float v2 = simd_shuffle_down(bv, sh);
                uint i2 = simd_shuffle_down(bi, sh);
                if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                    bv = v2;
                    bi = i2;
                }
            }
            uint best_i = simd_broadcast(bi, 0u);
            if (best_i < num_experts) {
                if (tid == 0u) {
                    s_keep[best_i] = 1u;
                }
                for (uint s = 0u; s < n_slots; ++s) {
                    if (tid + 32u * s == best_i) {
                        av[s] = as_type<float>(0xff800000u);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_idx < rows) {
        device const float* sig_ptr = (device const float*)(sig_buf + p.sig_off) + ulong(row_idx) * num_experts;
        device float* out_ptr = (device float*)(out_buf + p.out_off) + ulong(row_idx) * (top_k * 2u);
        for (uint s = 0u; s < n_slots; ++s) {
            uint e = tid + 32u * s;
            if (s_keep[e] == 0u) {
                rv[s] = as_type<float>(0xff800000u);
            }
        }
        for (uint ki = 0u; ki < top_k; ++ki) {
            float bv = as_type<float>(0xff800000u);
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < n_slots; ++s) {
                float v = rv[s];
                uint e = tid + 32u * s;
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
                float v2 = simd_shuffle_down(bv, sh);
                uint i2 = simd_shuffle_down(bi, sh);
                if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                    bv = v2;
                    bi = i2;
                }
            }
            float best_v = simd_broadcast(bv, 0u);
            uint best_i = simd_broadcast(bi, 0u);
            if (best_i < num_experts) {
                if (tid == 0u) {
                    tg_picked[row_idx][ki] = best_i;
                    tg_picked_sig[row_idx][ki] = (p.apply_softmax != 0u) ? best_v : sig_ptr[best_i];
                }
                for (uint s = 0u; s < n_slots; ++s) {
                    if (tid + 32u * s == best_i) {
                        rv[s] = as_type<float>(0xff800000u);
                    }
                }
            }
        }
        if (tid == 0u) {
            float sum = 0.0f;
            for (uint ki = 0u; ki < top_k; ++ki) sum += tg_picked_sig[row_idx][ki];
            float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
            for (uint ki = 0u; ki < top_k; ++ki) {
                out_ptr[ki] = float(tg_picked[row_idx][ki]);
                out_ptr[top_k + ki] = tg_picked_sig[row_idx][ki] * norm * p.routed_scaling;
            }
        }
    }
}

kernel void llada2_group_limited_gate_flat(
    device const char* sig_buf      [[buffer(0)]],
    device const char* route_buf    [[buffer(1)]],
    device char*       out_buf      [[buffer(2)]],
    constant Llada2GateParams& p    [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_simdgroup]]
) {
    const uint t = tgid;
    if (t >= p.rows) return;
    const uint num_experts = p.num_experts;
    const uint top_k = p.top_k;

    device const float* sig_ptr = (device const float*)(sig_buf + p.sig_off) + ulong(t) * num_experts;
    device const float* route_ptr = (device const float*)(route_buf + p.route_off) + ulong(t) * num_experts;
    device float* out_ptr = (device float*)(out_buf + p.out_off) + ulong(t) * (top_k * 2u);

    float rv[8];
    if (p.apply_softmax != 0u) {
        float lmax = as_type<float>(0xff800000u);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint e = uint(tid) + 32u * s;
            float x = (e < num_experts) ? sig_ptr[e] : as_type<float>(0xff800000u);
            rv[s] = x;
            lmax = max(lmax, x);
        }
        float gmax = simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint e = uint(tid) + 32u * s;
            float ex = (e < num_experts) ? exp(rv[s] - gmax) : 0.0f;
            rv[s] = ex;
            lsum += ex;
        }
        float inv_sum = 1.0f / simd_sum(lsum);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint e = uint(tid) + 32u * s;
            rv[s] = (e < num_experts) ? (rv[s] * inv_sum) : as_type<float>(0xff800000u);
        }
    } else {
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint e = uint(tid) + 32u * s;
            rv[s] = (e < num_experts) ? route_ptr[e] : as_type<float>(0xff800000u);
        }
    }

    uint my_pick_i = 0u;
    float my_pick_v = 0.0f;
    for (uint ki = 0u; ki < top_k; ++ki) {
        float bv = as_type<float>(0xff800000u);
        uint bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint e = uint(tid) + 32u * s;
            if (e < num_experts) {
                float v = rv[s];
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
        }
        #pragma unroll
        for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
            float v2 = simd_shuffle_down(bv, sh);
            uint i2 = simd_shuffle_down(bi, sh);
            if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                bv = v2;
                bi = i2;
            }
        }
        float best_v = simd_broadcast(bv, 0u);
        uint best_i = simd_broadcast(bi, 0u);
        if (best_i < num_experts) {
            if (uint(tid) == ki) {
                my_pick_i = best_i;
                my_pick_v = (p.apply_softmax != 0u) ? best_v : sig_ptr[best_i];
            }
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                if (uint(tid) + 32u * s == best_i) {
                    rv[s] = as_type<float>(0xff800000u);
                }
            }
        }
    }

    float sum = 0.0f;
    for (uint ki = 0u; ki < top_k; ++ki) {
        sum += simd_broadcast(my_pick_v, ushort(ki));
    }
    float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
    if (uint(tid) < top_k) {
        out_ptr[tid] = float(my_pick_i);
        out_ptr[top_k + tid] = my_pick_v * norm * p.routed_scaling;
    }
}
"#;

struct GatePipes {
    direct: ComputePipelineState,
    icb: ComputePipelineState,
    flat_direct: ComputePipelineState,
    flat_icb: ComputePipelineState,
    spec_direct: ComputePipelineState,
    spec_icb: ComputePipelineState,
}

static GATE_PIPES: OnceLock<Result<GatePipes, String>> = OnceLock::new();

fn gate_pipes() -> Result<&'static GatePipes, String> {
    GATE_PIPES
        .get_or_init(|| {
            let dev = crate::device::metal_device().ok_or("llada2_gate: no Metal device")?;
            let opts = CompileOptions::new();
            opts.set_fast_math_enabled(false);
            let lib = dev
                .device
                .new_library_with_source(MSL_SRC, &opts)
                .map_err(|e| format!("llada2_gate MSL compile: {e:?}"))?;
            let func = lib
                .get_function("llada2_group_limited_gate", None)
                .map_err(|e| format!("llada2_gate get_function: {e:?}"))?;
            let direct = dev
                .device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| format!("llada2_gate pipeline: {e:?}"))?;
            let desc = ComputePipelineDescriptor::new();
            desc.set_support_indirect_command_buffers(true);
            desc.set_compute_function(Some(&func));
            let icb = dev
                .device
                .new_compute_pipeline_state(&desc)
                .map_err(|e| format!("llada2_gate icb pipeline: {e:?}"))?;

            let flat_func = lib
                .get_function("llada2_group_limited_gate_flat", None)
                .map_err(|e| format!("llada2_gate get_function(flat): {e:?}"))?;
            let flat_direct = dev
                .device
                .new_compute_pipeline_state_with_function(&flat_func)
                .map_err(|e| format!("llada2_gate flat pipeline: {e:?}"))?;
            let flat_desc = ComputePipelineDescriptor::new();
            flat_desc.set_support_indirect_command_buffers(true);
            flat_desc.set_compute_function(Some(&flat_func));
            let flat_icb = dev
                .device
                .new_compute_pipeline_state(&flat_desc)
                .map_err(|e| format!("llada2_gate flat icb pipeline: {e:?}"))?;

            let spec_func = lib
                .get_function("llada2_group_limited_gate_spec", None)
                .map_err(|e| format!("llada2_gate get_function(spec): {e:?}"))?;
            let spec_direct = dev
                .device
                .new_compute_pipeline_state_with_function(&spec_func)
                .map_err(|e| format!("llada2_gate spec pipeline: {e:?}"))?;
            let spec_desc = ComputePipelineDescriptor::new();
            spec_desc.set_support_indirect_command_buffers(true);
            spec_desc.set_compute_function(Some(&spec_func));
            let spec_icb = dev
                .device
                .new_compute_pipeline_state(&spec_desc)
                .map_err(|e| format!("llada2_gate spec icb pipeline: {e:?}"))?;
            Ok(GatePipes {
                direct,
                icb,
                flat_direct,
                flat_icb,
                spec_direct,
                spec_icb,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[derive(Debug)]
struct Llada2GateMetalGpu;

impl MetalGpuKernel for Llada2GateMetalGpu {
    fn name(&self) -> &str {
        OP_NAME
    }

    fn profile_name(&self) -> &'static str {
        "llada2_group_limited_gate"
    }

    fn supports_icb(&self) -> bool {
        true
    }

    fn supports_64bit_offsets(&self) -> bool {
        true
    }

    fn io_pure_output(&self) -> bool {
        true
    }

    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let a = ParsedGateAttrs::from_bytes(d.attrs);
        a.validate_gpu()?;
        if d.inputs.len() < 2 {
            return Err("llada2_gate GPU: expected 2 inputs".into());
        }
        let rows = d.inputs[0].1 / a.num_experts;
        if d.inputs[1].1 != d.inputs[0].1 {
            return Err("llada2_gate GPU: sigmoid and routing score lengths differ".into());
        }
        if d.output.1 != rows * a.top_k * 2 {
            return Err(format!(
                "llada2_gate GPU: output len {} != rows*k*2 ({})",
                d.output.1,
                rows * a.top_k * 2
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let spec_budget = resolve_spec_budget(rows, &a);
        let use_flat = spec_budget == 0
            && a.n_group == 1
            && a.topk_group == 1
            && a.num_experts <= 256
            && a.top_k <= 32;
        let pipes = gate_pipes()?;
        let p = if spec_budget > 0 {
            &pipes.spec_direct
        } else if use_flat {
            &pipes.flat_direct
        } else {
            &pipes.direct
        };
        let (sig_buf, sig_off) = d.resolve_off(d.inputs[0].0);
        let (route_buf, route_off) = d.resolve_off(d.inputs[1].0);
        let (out_buf, out_off) = d.resolve_off(d.output.0);
        let params = Llada2GateParams {
            sig_off: sig_off as u64,
            route_off: route_off as u64,
            out_off: out_off as u64,
            rows,
            num_experts: a.num_experts,
            n_group: a.n_group,
            topk_group: a.topk_group,
            top_k: a.top_k,
            routed_scaling: a.routed_scaling,
            apply_softmax: u32::from(a.apply_softmax),
            spec_budget,
        };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(sig_buf), 0);
        d.encoder.set_buffer(1, Some(route_buf), 0);
        d.encoder.set_buffer(2, Some(out_buf), 0);
        d.encoder.set_bytes(
            3,
            std::mem::size_of::<Llada2GateParams>() as u64,
            &params as *const Llada2GateParams as *const _,
        );
        let (grid_w, tg_w) = if spec_budget > 0 {
            (1u64, 256u64)
        } else {
            (rows as u64, 32u64)
        };
        d.encoder.dispatch_thread_groups(
            MTLSize {
                width: grid_w,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let a = ParsedGateAttrs::from_bytes(d.attrs);
        a.validate_gpu()?;
        if d.inputs.len() < 2 {
            return Err("llada2_gate ICB: expected 2 inputs".into());
        }
        let rows = d.inputs[0].1 / a.num_experts;
        if d.inputs[1].1 != d.inputs[0].1 {
            return Err("llada2_gate ICB: sigmoid and routing score lengths differ".into());
        }
        if d.output.1 != rows * a.top_k * 2 {
            return Err(format!(
                "llada2_gate ICB: output len {} != rows*k*2 ({})",
                d.output.1,
                rows * a.top_k * 2
            ));
        }
        if rows == 0 {
            return Ok(false);
        }
        let spec_budget = resolve_spec_budget(rows, &a);
        let use_flat = spec_budget == 0
            && a.n_group == 1
            && a.topk_group == 1
            && a.num_experts <= 256
            && a.top_k <= 32;
        let pipes = gate_pipes()?;
        let p = if spec_budget > 0 {
            &pipes.spec_icb
        } else if use_flat {
            &pipes.flat_icb
        } else {
            &pipes.icb
        };
        let (sig_buf, sig_off) = d.resolve_off(d.inputs[0].0);
        let (route_buf, route_off) = d.resolve_off(d.inputs[1].0);
        let (out_buf, out_off) = d.resolve_off(d.output.0);
        let params = Llada2GateParams {
            sig_off: sig_off as u64,
            route_off: route_off as u64,
            out_off: out_off as u64,
            rows,
            num_experts: a.num_experts,
            n_group: a.n_group,
            topk_group: a.topk_group,
            top_k: a.top_k,
            routed_scaling: a.routed_scaling,
            apply_softmax: u32::from(a.apply_softmax),
            spec_budget,
        };
        assert!(std::mem::size_of::<Llada2GateParams>() <= crate::icb::CONSTANTS_BYTES_PER_CMD);
        unsafe {
            let dst = (d.constants.contents() as *mut u8).add(d.cb_off) as *mut Llada2GateParams;
            std::ptr::write(dst, params);
        }
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(sig_buf), 0);
        d.cmd.set_kernel_buffer(1, Some(route_buf), 0);
        d.cmd.set_kernel_buffer(2, Some(out_buf), 0);
        d.cmd
            .set_kernel_buffer(3, Some(d.constants), d.cb_off as u64);
        let (grid_w, tg_w) = if spec_budget > 0 {
            (1u64, 256u64)
        } else {
            (rows as u64, 32u64)
        };
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: grid_w,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        Ok(true)
    }
}

#[derive(Debug)]
struct Llada2GateMetal;

impl MetalKernel for Llada2GateMetal {
    fn name(&self) -> &str {
        OP_NAME
    }

    fn execute(
        &self,
        inputs: &[(&[u8], &Shape)],
        output: (&mut [u8], &Shape),
        attrs: &[u8],
    ) -> Result<(), String> {
        let sig_bytes = inputs[0].0;
        let route_bytes = inputs[1].0;
        let out_bytes = output.0;
        if !sig_bytes.len().is_multiple_of(4)
            || !route_bytes.len().is_multiple_of(4)
            || !out_bytes.len().is_multiple_of(4)
        {
            return Err("gate: non-f32-aligned buffers".into());
        }
        let sig = bytemuck::cast_slice::<u8, f32>(sig_bytes);
        let route = bytemuck::cast_slice::<u8, f32>(route_bytes);
        let out = bytemuck::cast_slice_mut::<u8, f32>(out_bytes);
        let parsed = ParsedGateAttrs::from_bytes(attrs);
        if parsed.apply_softmax {
            let ne = parsed.num_experts as usize;
            let mut soft = vec![0.0f32; sig.len()];
            for (src_row, dst_row) in sig.chunks_exact(ne).zip(soft.chunks_exact_mut(ne)) {
                let m = src_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (d, &x) in dst_row.iter_mut().zip(src_row.iter()) {
                    let e = (x - m).exp();
                    *d = e;
                    sum += e;
                }
                let inv = 1.0f32 / sum;
                for d in dst_row.iter_mut() {
                    *d *= inv;
                }
            }
            let base_attrs = if attrs.len() >= 20 {
                &attrs[..20]
            } else {
                attrs
            };
            return rlx_cpu::llada2_gate::execute_gate_f32(&soft, &soft, out, base_attrs);
        }
        rlx_cpu::llada2_gate::execute_gate_f32(sig, route, out, attrs)
    }
}

pub fn register() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        register_metal_gpu_kernel(Arc::new(Llada2GateMetalGpu));
        register_metal_kernel(Arc::new(Llada2GateMetal));
    });
}
