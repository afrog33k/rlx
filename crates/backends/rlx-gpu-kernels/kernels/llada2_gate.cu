// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// On-device LLaDA2 / Qwen3.5+ group-limited MoE router gate.
// Matches `rlx_cpu::llada2_gate::execute_gate_f32` tie-breaking and
// renormalization exactness without any D2H/H2D round-trip.

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFFFFFFFFFull
#else
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFu
#endif

extern "C" __global__ void llada2_group_limited_gate(
    float* arena,
    unsigned long long sig_off,
    unsigned long long route_off,
    unsigned long long out_off,
    unsigned int rows,
    unsigned int num_experts,
    unsigned int n_group,
    unsigned int topk_group,
    unsigned int top_k,
    float routed_scaling
) {
    unsigned int t = blockIdx.x;
    if (t >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int epg = num_experts / n_group;

    __shared__ float s_route[512];
    __shared__ float s_gscore[512];
    __shared__ unsigned char s_gsel[512];
    __shared__ unsigned char s_esel[512];
    __shared__ unsigned int s_picked[64];

    unsigned long long row_in = (unsigned long long)t * (unsigned long long)num_experts;
    for (unsigned int i = tid; i < num_experts; i += 32u) {
        s_route[i] = arena[route_off + row_in + (unsigned long long)i];
        s_esel[i] = 0u;
    }
    for (unsigned int g = tid; g < n_group; g += 32u) {
        s_gsel[g] = 0u;
    }
    __syncthreads();

    // Group scores: sum of top-2 routing scores in each group.
    for (unsigned int g = tid; g < n_group; g += 32u) {
        unsigned int base = g * epg;
        float t0 = __int_as_float(0xff800000);
        float t1 = __int_as_float(0xff800000);
        for (unsigned int j = 0u; j < epg; j++) {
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
    __syncthreads();

    // Select top `topk_group` groups sequentially on lane 0 with strict `>`
    // so equal group scores break toward the smallest group index (stable sort).
    if (tid == 0u) {
        for (unsigned int k = 0u; k < topk_group; k++) {
            bool has = false;
            float best_v = 0.0f;
            unsigned int best_g = 0u;
            for (unsigned int g = 0u; g < n_group; g++) {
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
    __syncthreads();

    // Pick top `top_k` experts across selected groups via warp argmax passes.
    for (unsigned int ki = 0u; ki < top_k; ki++) {
        float bv = __int_as_float(0xff800000);
        unsigned int bi = 0xFFFFFFFFu;
        for (unsigned int i = tid; i < num_experts; i += 32u) {
            if (s_gsel[i / epg] != 0u && s_esel[i] == 0u) {
                float v = s_route[i];
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        #pragma unroll
        for (unsigned int s = 16u; s > 0u; s >>= 1u) {
            float v2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, bv, s, 32);
            unsigned int i2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, bi, s, 32);
            if (i2 != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v2 > bv || (v2 == bv && i2 < bi))) {
                bv = v2;
                bi = i2;
            }
        }
        if (tid == 0u && bi < num_experts) {
            s_picked[ki] = bi;
            s_esel[bi] = 1u;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sum = 0.0f;
        float picked_sig[64];
        for (unsigned int ki = 0u; ki < top_k; ki++) {
            float sv = arena[sig_off + row_in + (unsigned long long)s_picked[ki]];
            picked_sig[ki] = sv;
            sum += sv;
        }
        float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
        unsigned long long row_out = (unsigned long long)t * (unsigned long long)(top_k * 2u);
        for (unsigned int ki = 0u; ki < top_k; ki++) {
            arena[out_off + row_out + (unsigned long long)ki] = (float)s_picked[ki];
            arena[out_off + row_out + (unsigned long long)(top_k + ki)] =
                picked_sig[ki] * norm * routed_scaling;
        }
    }
}
