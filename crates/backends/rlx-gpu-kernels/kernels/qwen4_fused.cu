// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Portable CUDA + HIP Phase-1 fused kernels for Qwen4-35B-A3B (`rlx-qwen4exp`):
//   - Hyper-connection (hc.rs) suite: grouped RMSNorm, low-rank scaled SiLU,
//     gated stream collapse, and residual inject combine.
//   - MoE (moe.rs) suite: 2-input SwiGLU and routed+shared weighted combine.
//
// All kernels operate on the f32-uniform arena in pure f32 accumulation to
// match portable HIR parity (< 1e-5 relative error).

#define QWEN4_NORM_BLOCK 256

__device__ __forceinline__ float qwen4_shfl_down(float v, unsigned int delta) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, delta);
#else
    return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

__device__ __forceinline__ float qwen4_block_sum(
    float v,
    float* smem,
    unsigned int tid,
    unsigned int bsz
) {
    smem[tid] = v;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off >= 32u; s_off >>= 1) {
        if (tid < s_off) {
            smem[tid] += smem[tid + s_off];
        }
        __syncthreads();
    }
    if (tid < 32u) {
        float w = (tid < bsz) ? smem[tid] : 0.0f;
        if (bsz > 16u) w += qwen4_shfl_down(w, 16u);
        if (bsz > 8u) w += qwen4_shfl_down(w, 8u);
        if (bsz > 4u) w += qwen4_shfl_down(w, 4u);
        if (bsz > 2u) w += qwen4_shfl_down(w, 2u);
        if (bsz > 1u) w += qwen4_shfl_down(w, 1u);
        if (tid == 0u) smem[0] = w;
    }
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float qwen4_smem_sum(
    float v,
    float* smem,
    unsigned int tid,
    unsigned int bsz
) {
    smem[tid] = v;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) {
            smem[tid] += smem[tid + s_off];
        }
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

// Grouped RMSNorm over [outer, d] where `outer = s * hc` and `gamma` is [hc, d].
// Two-pass mean(x^2) = mean((x - mean)^2) + mean^2 matches rlx_norm / rlx-cpu.
extern "C" __global__ void qwen4_hc_grouped_rms_norm(
    float* arena,
    unsigned int x_off,
    unsigned int gamma_off,
    unsigned int out_off,
    unsigned int outer,
    unsigned int hc,
    unsigned int d,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= outer) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int h = row % hc;
    unsigned int x_base = x_off + row * d;
    unsigned int g_base = gamma_off + h * d;
    unsigned int out_base = out_off + row * d;
    float n_inv = 1.0f / (float)d;

    __shared__ float smem[QWEN4_NORM_BLOCK];

    if (d <= QWEN4_NORM_BLOCK * 8u && bsz == QWEN4_NORM_BLOCK) {
        float xr[8];
        float local_sum = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                float xv = arena[x_base + i];
                xr[k] = xv;
                local_sum += xv;
            }
        }
        float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

        float local_sq = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                float diff = xr[k] - mean;
                local_sq += diff * diff;
            }
        }
        float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
        float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                arena[out_base + i] = xr[k] * inv_rms * arena[g_base + i];
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (unsigned int i = tid; i < d; i += bsz) {
        local_sum += arena[x_base + i];
    }
    float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

    float local_sq = 0.0f;
    for (unsigned int i = tid; i < d; i += bsz) {
        float diff = arena[x_base + i] - mean;
        local_sq += diff * diff;
    }
    float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
    float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

    for (unsigned int i = tid; i < d; i += bsz) {
        arena[out_base + i] = arena[x_base + i] * inv_rms * arena[g_base + i];
    }
}

// Low-rank HC activation: silu(lo * inv_hc).
extern "C" __global__ void qwen4_hc_lo_silu(
    float* arena,
    unsigned int lo_off,
    unsigned int out_off,
    unsigned int n,
    float inv_hc
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = arena[lo_off + i] * inv_hc;
    arena[out_off + i] = v / (1.0f + expf(-v));
}

// HC gated stream collapse: mixed[0, s, d] = mean_h(sigmoid(gate[s, h, d]) * xn[s, h, d]).
extern "C" __global__ void qwen4_hc_mix_collapse(
    float* arena,
    unsigned int xn_off,
    unsigned int gate_off,
    unsigned int out_off,
    unsigned int s,
    unsigned int hc,
    unsigned int d
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = s * d;
    if (idx >= total) return;
    unsigned int si = idx / d;
    unsigned int di = idx - si * d;
    float acc = 0.0f;
    for (unsigned int h = 0u; h < hc; ++h) {
        unsigned int off = (si * hc + h) * d + di;
        float g = 1.0f / (1.0f + expf(-arena[gate_off + off]));
        acc += arena[xn_off + off] * g;
    }
    arena[out_off + idx] = acc / (float)hc;
}

// HC residual combine: residual[1, s, hc, d] + y[1, s, d] * (2 * sigmoid(inject_raw[s, hc] * inv_hc)).
extern "C" __global__ void qwen4_hc_combine(
    float* arena,
    unsigned int res_off,
    unsigned int y_off,
    unsigned int inject_off,
    unsigned int out_off,
    unsigned int s,
    unsigned int hc,
    unsigned int d,
    float inv_hc
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = s * hc * d;
    if (idx >= total) return;
    unsigned int sh = idx / d;
    unsigned int di = idx - sh * d;
    unsigned int si = sh / hc;
    float t = arena[inject_off + sh] * inv_hc;
    float w = 2.0f * (1.0f / (1.0f + expf(-t)));
    arena[out_off + idx] = arena[res_off + idx] + arena[y_off + si * d + di] * w;
}

// Two-input SwiGLU: silu(gate) * up.
extern "C" __global__ void qwen4_swiglu2(
    float* arena,
    unsigned int gate_off,
    unsigned int up_off,
    unsigned int out_off,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long idx = (unsigned long long)i;
    float g = arena[(unsigned long long)gate_off + idx];
    float u = arena[(unsigned long long)up_off + idx];
    arena[(unsigned long long)out_off + idx] = (g / (1.0f + expf(-g))) * u;
}

// MoE combine: sum_k(down_3d[s, k, d] * top_probs[s, k]) + shared[s, d] * sigmoid(sgate[s, 1]).
extern "C" __global__ void qwen4_moe_combine(
    float* arena,
    unsigned int down_off,
    unsigned int probs_off,
    unsigned int shared_off,
    unsigned int sgate_off,
    unsigned int out_off,
    unsigned int s,
    unsigned int top_k,
    unsigned int d
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = s * d;
    if (idx >= total) return;
    unsigned int r = idx / d;
    unsigned int col = idx - r * d;
    unsigned int p_base = r * top_k;
    unsigned int d_base = p_base * d + col;
    float acc = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) {
        acc += arena[down_off + d_base + k * d] * arena[probs_off + p_base + k];
    }
    float gate = 1.0f / (1.0f + expf(-arena[sgate_off + r]));
    arena[out_off + idx] = acc + arena[shared_off + idx] * gate;
}

// Strided variant reading `top_probs[s, probs_stride]` and `sgate[s, sgate_stride]` directly.
extern "C" __global__ void qwen4_moe_combine_strided(
    float* arena,
    unsigned int down_off,
    unsigned int probs_off,
    unsigned int shared_off,
    unsigned int sgate_off,
    unsigned int out_off,
    unsigned int s,
    unsigned int top_k,
    unsigned int d,
    unsigned int probs_stride,
    unsigned int sgate_stride
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = s * d;
    if (idx >= total) return;
    unsigned int r = idx / d;
    unsigned int col = idx - r * d;
    unsigned int d_base = r * top_k * d + col;
    unsigned int p_base = r * probs_stride;
    float acc = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) {
        acc += arena[down_off + d_base + k * d] * arena[probs_off + p_base + k];
    }
    float gate = 1.0f / (1.0f + expf(-arena[sgate_off + r * sgate_stride]));
    arena[out_off + idx] = acc + arena[shared_off + idx] * gate;
}

// Fused HC residual combine + next HC grouped RMSNorm:
//   combine_out[row, d] = res[row, d] + y[si, d] * (2 * sigmoid(inject[row] * inv_hc))
//   norm_out[row, d]    = GroupedRMSNorm(combine_out)[row, d] * gamma[h, d]
// Keeps `combine_out` in registers across the two-pass RMSNorm so the intermediate
// `[s, hc, d]` tensor never round-trips through global memory.
extern "C" __global__ void qwen4_hc_combine_rms_norm(
    float* arena,
    unsigned int res_off,
    unsigned int y_off,
    unsigned int inject_off,
    unsigned int gamma_off,
    unsigned int combine_out_off,
    unsigned int norm_out_off,
    unsigned int s,
    unsigned int hc,
    unsigned int d,
    float inv_hc,
    float eps
) {
    unsigned int row = blockIdx.x;
    unsigned int outer = s * hc;
    if (row >= outer) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int si = row / hc;
    unsigned int h = row - si * hc;
    unsigned int row_base = row * d;
    unsigned int y_base = y_off + si * d;
    unsigned int g_base = gamma_off + h * d;
    float t = arena[inject_off + row] * inv_hc;
    float w = 2.0f * (1.0f / (1.0f + expf(-t)));
    float n_inv = 1.0f / (float)d;

    __shared__ float smem[QWEN4_NORM_BLOCK];

    if (d <= QWEN4_NORM_BLOCK * 8u && bsz == QWEN4_NORM_BLOCK) {
        if ((((res_off | y_off | gamma_off | combine_out_off | norm_out_off | d) & 3u) == 0u)) {
            float xr[8];
            float local_sum = 0.0f;
            unsigned int n4 = d >> 2u;
            #pragma unroll
            for (unsigned int k = 0u; k < 2u; ++k) {
                unsigned int i4 = tid + k * QWEN4_NORM_BLOCK;
                if (i4 < n4) {
                    unsigned int i = i4 << 2u;
                    float4 r = *reinterpret_cast<const float4*>(arena + res_off + row_base + i);
                    float4 y = *reinterpret_cast<const float4*>(arena + y_base + i);
                    float c0 = r.x + y.x * w;
                    float c1 = r.y + y.y * w;
                    float c2 = r.z + y.z * w;
                    float c3 = r.w + y.w * w;
                    *reinterpret_cast<float4*>(arena + combine_out_off + row_base + i) =
                        make_float4(c0, c1, c2, c3);
                    xr[k * 4u + 0u] = c0;
                    xr[k * 4u + 1u] = c1;
                    xr[k * 4u + 2u] = c2;
                    xr[k * 4u + 3u] = c3;
                    local_sum += c0 + c1 + c2 + c3;
                }
            }
            float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

            float local_sq = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 2u; ++k) {
                unsigned int i4 = tid + k * QWEN4_NORM_BLOCK;
                if (i4 < n4) {
                    float d0 = xr[k * 4u + 0u] - mean;
                    float d1 = xr[k * 4u + 1u] - mean;
                    float d2 = xr[k * 4u + 2u] - mean;
                    float d3 = xr[k * 4u + 3u] - mean;
                    local_sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                }
            }
            float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
            float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

            #pragma unroll
            for (unsigned int k = 0u; k < 2u; ++k) {
                unsigned int i4 = tid + k * QWEN4_NORM_BLOCK;
                if (i4 < n4) {
                    unsigned int i = i4 << 2u;
                    float4 g = *reinterpret_cast<const float4*>(arena + g_base + i);
                    *reinterpret_cast<float4*>(arena + norm_out_off + row_base + i) = make_float4(
                        xr[k * 4u + 0u] * inv_rms * g.x,
                        xr[k * 4u + 1u] * inv_rms * g.y,
                        xr[k * 4u + 2u] * inv_rms * g.z,
                        xr[k * 4u + 3u] * inv_rms * g.w
                    );
                }
            }
            return;
        }
        float xr[8];
        float local_sum = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                float c = arena[res_off + row_base + i] + arena[y_base + i] * w;
                arena[combine_out_off + row_base + i] = c;
                xr[k] = c;
                local_sum += c;
            }
        }
        float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

        float local_sq = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                float diff = xr[k] - mean;
                local_sq += diff * diff;
            }
        }
        float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
        float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < d) {
                arena[norm_out_off + row_base + i] = xr[k] * inv_rms * arena[g_base + i];
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (unsigned int i = tid; i < d; i += bsz) {
        float c = arena[res_off + row_base + i] + arena[y_base + i] * w;
        arena[combine_out_off + row_base + i] = c;
        local_sum += c;
    }
    float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

    float local_sq = 0.0f;
    for (unsigned int i = tid; i < d; i += bsz) {
        float diff = arena[combine_out_off + row_base + i] - mean;
        local_sq += diff * diff;
    }
    float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
    float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

    for (unsigned int i = tid; i < d; i += bsz) {
        arena[norm_out_off + row_base + i] =
            arena[combine_out_off + row_base + i] * inv_rms * arena[g_base + i];
    }
}

// Fused Softmax + TopK renormalization for Qwen4 MoE router (n_group=1, topk_group=1,
// num_experts <= 512, top_k <= 64). Matches `softmax_strided` + `llada2_group_limited_gate`
// bit-for-bit using 256 threads per row.
extern "C" __global__ void qwen4_moe_router(
    float* arena,
    unsigned int logits_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int num_experts,
    unsigned int in_row_stride,
    unsigned int top_k,
    float routed_scaling
) {
    unsigned int r = blockIdx.x;
    if (r >= rows || num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 64u) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int in_base = logits_off + r * in_row_stride;

    __shared__ float s_probs[512];
    __shared__ unsigned char s_esel[512];
    __shared__ float s_red[256];
    __shared__ unsigned int s_idx[256];
    __shared__ unsigned int s_picked[64];
    __shared__ float s_picked_p[64];

    float local_max = -3.4e38f;
    for (unsigned int j = tid; j < num_experts; j += bsz) {
        local_max = fmaxf(local_max, arena[in_base + j]);
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s_off]);
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();

    double local_sum = 0.0;
    for (unsigned int j = tid; j < num_experts; j += bsz) {
        float e = expf(arena[in_base + j] - row_max);
        s_probs[j] = e;
        local_sum += (double)e;
        s_esel[j] = 0u;
    }
    s_red[tid] = (float)local_sum;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) s_red[tid] += s_red[tid + s_off];
        __syncthreads();
    }
    float inv_sum = 1.0f / s_red[0];
    __syncthreads();

    for (unsigned int j = tid; j < num_experts; j += bsz) {
        s_probs[j] *= inv_sum;
    }
    __syncthreads();

    for (unsigned int ki = 0u; ki < top_k; ++ki) {
        float bv = __int_as_float(0xff800000);
        unsigned int bi = 0xFFFFFFFFu;
        for (unsigned int j = tid; j < num_experts; j += bsz) {
            if (s_esel[j] == 0u) {
                float v = s_probs[j];
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && j < bi)) {
                    bv = v;
                    bi = j;
                }
            }
        }
        s_red[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();
        for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
            if (tid < s_off) {
                float v2 = s_red[tid + s_off];
                unsigned int i2 = s_idx[tid + s_off];
                if (i2 != 0xFFFFFFFFu &&
                    (s_idx[tid] == 0xFFFFFFFFu || v2 > s_red[tid] ||
                     (v2 == s_red[tid] && i2 < s_idx[tid]))) {
                    s_red[tid] = v2;
                    s_idx[tid] = i2;
                }
            }
            __syncthreads();
        }
        if (tid == 0u && s_idx[0] < num_experts) {
            s_picked[ki] = s_idx[0];
            s_picked_p[ki] = s_red[0];
            s_esel[s_idx[0]] = 1u;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (unsigned int ki = 0u; ki < top_k; ++ki) {
            sum += s_picked_p[ki];
        }
        float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
        unsigned int row_out = out_off + r * (top_k * 2u);
        for (unsigned int ki = 0u; ki < top_k; ++ki) {
            arena[row_out + ki] = (float)s_picked[ki];
            arena[row_out + top_k + ki] = s_picked_p[ki] * norm * routed_scaling;
        }
    }
}

// Shared softmax + greedy top-k + normalization finisher for MoE routers.
// Expects `s_probs[0..num_experts]` populated with raw router logits and
// `s_esel[0..num_experts]` cleared to 0; caller handles `__syncthreads()` before.
__device__ void qwen4_router_softmax_topk(
    float* arena,
    unsigned int out_off,
    unsigned int r,
    unsigned int num_experts,
    unsigned int top_k,
    float routed_scaling,
    unsigned int tid,
    unsigned int bsz,
    float* s_probs,
    unsigned char* s_esel,
    float* s_red,
    unsigned int* s_idx,
    unsigned int* s_picked,
    float* s_picked_p
) {
    float local_max = -3.4e38f;
    for (unsigned int j = tid; j < num_experts; j += bsz) {
        local_max = fmaxf(local_max, s_probs[j]);
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s_off]);
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();

    double local_sum = 0.0;
    for (unsigned int j = tid; j < num_experts; j += bsz) {
        float e = expf(s_probs[j] - row_max);
        s_probs[j] = e;
        local_sum += (double)e;
    }
    s_red[tid] = (float)local_sum;
    __syncthreads();
    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) s_red[tid] += s_red[tid + s_off];
        __syncthreads();
    }
    float inv_sum = 1.0f / s_red[0];
    __syncthreads();

    for (unsigned int j = tid; j < num_experts; j += bsz) {
        s_probs[j] *= inv_sum;
    }
    __syncthreads();

    for (unsigned int ki = 0u; ki < top_k; ++ki) {
        float bv = __int_as_float(0xff800000);
        unsigned int bi = 0xFFFFFFFFu;
        for (unsigned int j = tid; j < num_experts; j += bsz) {
            if (s_esel[j] == 0u) {
                float v = s_probs[j];
                if (bi == 0xFFFFFFFFu || v > bv || (v == bv && j < bi)) {
                    bv = v;
                    bi = j;
                }
            }
        }
        s_red[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();
        for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
            if (tid < s_off) {
                float v2 = s_red[tid + s_off];
                unsigned int i2 = s_idx[tid + s_off];
                if (i2 != 0xFFFFFFFFu &&
                    (s_idx[tid] == 0xFFFFFFFFu || v2 > s_red[tid] ||
                     (v2 == s_red[tid] && i2 < s_idx[tid]))) {
                    s_red[tid] = v2;
                    s_idx[tid] = i2;
                }
            }
            __syncthreads();
        }
        if (tid == 0u && s_idx[0] < num_experts) {
            s_picked[ki] = s_idx[0];
            s_picked_p[ki] = s_red[0];
            s_esel[s_idx[0]] = 1u;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (unsigned int ki = 0u; ki < top_k; ++ki) {
            sum += s_picked_p[ki];
        }
        float norm = (top_k > 1u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
        unsigned int row_out = out_off + r * (top_k * 2u);
        for (unsigned int ki = 0u; ki < top_k; ++ki) {
            arena[row_out + ki] = (float)s_picked[ki];
            arena[row_out + top_k + ki] = s_picked_p[ki] * norm * routed_scaling;
        }
    }
}

// 1-launch MoE router projection + softmax + top-k renormalization + sgate write.
// Fuses `Matmul(rows, k, num_experts + 1)` with `qwen4_moe_router`.
extern "C" __global__ void qwen4_moe_router_proj(
    float* arena,
    unsigned int a_off,
    unsigned int b_off,
    unsigned int logits_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int k,
    unsigned int num_experts,
    unsigned int in_row_stride,
    unsigned int top_k,
    float routed_scaling
) {
    unsigned int r = blockIdx.x;
    if (r >= rows || k == 0u || num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 64u) {
        return;
    }
    if (in_row_stride <= num_experts) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int x_base = a_off + r * k;

    __shared__ float s_x[256];
    __shared__ float s_probs[512];
    __shared__ unsigned char s_esel[512];
    __shared__ float s_red[256];
    __shared__ unsigned int s_idx[256];
    __shared__ unsigned int s_picked[64];
    __shared__ float s_picked_p[64];

    unsigned int j0 = tid;
    unsigned int j1 = tid + bsz;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned int kb = 0u; kb < k; kb += 256u) {
        unsigned int klen = k - kb;
        if (klen > 256u) klen = 256u;
        if (tid < klen) {
            s_x[tid] = arena[x_base + kb + tid];
        }
        __syncthreads();
        const float* w_ptr = arena + b_off + (unsigned long long)kb * in_row_stride;
        #pragma unroll 8
        for (unsigned int kk = 0u; kk < klen; ++kk) {
            float xv = s_x[kk];
            if (j0 <= num_experts) acc0 = fmaf(xv, w_ptr[j0], acc0);
            if (j1 <= num_experts) acc1 = fmaf(xv, w_ptr[j1], acc1);
            w_ptr += in_row_stride;
        }
        __syncthreads();
    }

    if (j0 < num_experts) {
        s_probs[j0] = acc0;
        s_esel[j0] = 0u;
    } else if (j0 == num_experts) {
        arena[logits_off + r * in_row_stride + num_experts] = acc0;
    }
    if (j1 < num_experts) {
        s_probs[j1] = acc1;
        s_esel[j1] = 0u;
    } else if (j1 == num_experts) {
        arena[logits_off + r * in_row_stride + num_experts] = acc1;
    }
    __syncthreads();

    qwen4_router_softmax_topk(
        arena, out_off, r, num_experts, top_k, routed_scaling,
        tid, bsz, s_probs, s_esel, s_red, s_idx, s_picked, s_picked_p
    );
}

// Atomic-free split-K F32 projection for MoE router (`rows <= 8`, `in_row_stride <= 513`).
// Grid: (ceil(in_row_stride / 32), k_splits, rows), Block: (256, 1, 1) (8 k-workers x 32 cols).
// Writes deterministic K-split partials into `scratch_off[rows, k_splits, in_row_stride]`.
extern "C" __global__ void qwen4_router_splitk_f32(
    float* arena,
    unsigned int a_off,
    unsigned int b_off,
    unsigned long long scratch_off,
    unsigned int rows,
    unsigned int k,
    unsigned int in_row_stride,
    unsigned int k_splits
) {
    unsigned int r = blockIdx.z;
    unsigned int split = blockIdx.y;
    if (r >= rows || split >= k_splits) return;
    unsigned int tid = threadIdx.x;
    unsigned int col_in_tile = tid & 31u;
    unsigned int kw = tid >> 5u;
    unsigned int col = blockIdx.x * 32u + col_in_tile;

    unsigned int k_start = (k * split) / k_splits;
    unsigned int k_end = (k * (split + 1u)) / k_splits;

    __shared__ float smem[8][32];
    float acc = 0.0f;
    if (col < in_row_stride) {
        const float* a_ptr = arena + a_off + (unsigned long long)r * k;
        const float* b_ptr = arena + b_off + col;
        for (unsigned int kk = k_start + kw; kk < k_end; kk += 8u) {
            acc = fmaf(a_ptr[kk], b_ptr[(unsigned long long)kk * (unsigned long long)in_row_stride], acc);
        }
    }
    smem[kw][col_in_tile] = acc;
    __syncthreads();

    if (kw == 0u && col < in_row_stride) {
        float sum = smem[0][col_in_tile] + smem[1][col_in_tile]
                  + smem[2][col_in_tile] + smem[3][col_in_tile]
                  + smem[4][col_in_tile] + smem[5][col_in_tile]
                  + smem[6][col_in_tile] + smem[7][col_in_tile];
        arena[scratch_off + (unsigned long long)(r * k_splits + split) * in_row_stride + col] = sum;
    }
}

// Deterministic reduction of `qwen4_router_splitk_f32` partials + softmax + top-k + sgate write.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void qwen4_router_reduce_topk(
    float* arena,
    unsigned long long scratch_off,
    unsigned int logits_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int num_experts,
    unsigned int in_row_stride,
    unsigned int top_k,
    unsigned int k_splits,
    float routed_scaling
) {
    unsigned int r = blockIdx.x;
    if (r >= rows || num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 64u) {
        return;
    }
    if (in_row_stride <= num_experts) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;

    __shared__ float s_probs[512];
    __shared__ unsigned char s_esel[512];
    __shared__ float s_red[256];
    __shared__ unsigned int s_idx[256];
    __shared__ unsigned int s_picked[64];
    __shared__ float s_picked_p[64];

    unsigned long long row_base = scratch_off + (unsigned long long)(r * k_splits) * in_row_stride;
    for (unsigned int j = tid; j <= num_experts; j += bsz) {
        float acc = 0.0f;
        for (unsigned int sp = 0u; sp < k_splits; ++sp) {
            acc += arena[row_base + (unsigned long long)sp * in_row_stride + j];
        }
        if (j < num_experts) {
            s_probs[j] = acc;
            s_esel[j] = 0u;
        } else {
            arena[logits_off + r * in_row_stride + num_experts] = acc;
        }
    }
    __syncthreads();

    qwen4_router_softmax_topk(
        arena, out_off, r, num_experts, top_k, routed_scaling,
        tid, bsz, s_probs, s_esel, s_red, s_idx, s_picked, s_picked_p
    );
}

// Fused sigmoid(gate) * y, supporting optional strided gate read (`row_stride > 0`).
extern "C" __global__ void qwen4_sigmoid_mul(
    float* arena,
    unsigned int y_off,
    unsigned int gate_off,
    unsigned int out_off,
    unsigned int n,
    unsigned int row_elems,
    unsigned int row_stride
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int g_idx = (row_stride != 0u)
        ? ((i / row_elems) * row_stride + (i % row_elems))
        : i;
    float g = 1.0f / (1.0f + expf(-arena[gate_off + g_idx]));
    arena[out_off + i] = arena[y_off + i] * g;
}

// Fused carried causal/dilated depthwise conv1d (+ optional SiLU, next_state, padded export).
// Output packs [conv (seq rows) | optional next (hist rows) | optional padded (hist+seq rows)].
extern "C" __global__ void qwen4_carried_conv1d(
    float* arena,
    unsigned int x_off,
    unsigned int state_off,
    unsigned int w_off,
    unsigned int shift_off,
    unsigned int out_off,
    unsigned int seq,
    unsigned int channels,
    unsigned int k,
    unsigned int dilation,
    unsigned int flags
) {
    unsigned int hist = (k - 1u) * dilation;
    unsigned int padded_rows = hist + seq;
    bool apply_silu = (flags & 1u) != 0u;
    bool has_shift = (flags & 2u) != 0u;
    bool export_next = (flags & 4u) != 0u;
    bool export_padded = (flags & 8u) != 0u;
    unsigned int next_rows = export_next ? hist : 0u;
    unsigned int pad_out_rows = export_padded ? padded_rows : 0u;
    unsigned int total_rows = seq + next_rows + pad_out_rows;

    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_rows * channels) return;
    unsigned int row = i / channels;
    unsigned int c = i - row * channels;

    if (row < seq) {
        float acc = 0.0f;
        for (unsigned int j = 0u; j < k; ++j) {
            unsigned int p_t = hist - (k - 1u - j) * dilation + row;
            float pv = (p_t < hist)
                ? arena[state_off + p_t * channels + c]
                : arena[x_off + (p_t - hist) * channels + c];
            float term = __fmul_rn(pv, arena[w_off + c * k + j]);
            acc = (j == 0u) ? term : __fadd_rn(acc, term);
        }
        if (apply_silu) {
            float nx = fminf(fmaxf(-acc, -88.0f), 88.0f);
            acc = acc / (1.0f + expf(nx));
        }
        arena[out_off + row * channels + c] = acc;
    } else if (export_next && row < seq + hist) {
        unsigned int t = row - seq;
        int sh = has_shift ? (int)rintf(arena[shift_off]) : 0;
        int idx = (int)seq + (int)t + sh;
        if (idx < 0) idx = 0;
        if (idx >= (int)padded_rows) idx = (int)padded_rows - 1;
        unsigned int uidx = (unsigned int)idx;
        arena[out_off + row * channels + c] = (uidx < hist)
            ? arena[state_off + uidx * channels + c]
            : arena[x_off + (uidx - hist) * channels + c];
    } else {
        unsigned int pt = row - seq - next_rows;
        arena[out_off + row * channels + c] = (pt < hist)
            ? arena[state_off + pt * channels + c]
            : arena[x_off + (pt - hist) * channels + c];
    }
}

// Ring-backed carried causal/dilated depthwise conv1d (+ optional SiLU).
// Reads conv_write = ctrl[4] from arena[ctrl_off + 4], reads pre-conv history
// from conv_ring_off[(conv_write - rel) % ring_slots], and records x[0..seq-1]
// into conv_ring_off[(conv_write + row) % ring_slots] in-place (disjoint slots
// since ring_slots >= seq + hist).
extern "C" __global__ void qwen4_carried_conv1d_ring(
    float* arena,
    unsigned int x_off,
    unsigned int conv_ring_off,
    unsigned int w_off,
    unsigned int ctrl_off,
    unsigned int out_off,
    unsigned int seq,
    unsigned int channels,
    unsigned int k,
    unsigned int dilation,
    unsigned int flags,
    unsigned int ring_slots
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= seq * channels || ring_slots == 0u) return;
    unsigned int row = i / channels;
    unsigned int c = i - row * channels;
    unsigned int conv_write = (unsigned int)arena[ctrl_off + 4u] % ring_slots;
    bool apply_silu = (flags & 1u) != 0u;

    float acc = 0.0f;
    for (unsigned int j = 0u; j < k; ++j) {
        int rel = (int)row - (int)(k - 1u - j) * (int)dilation;
        float pv;
        if (rel >= 0) {
            pv = arena[x_off + (unsigned int)rel * channels + c];
        } else {
            unsigned int back = (unsigned int)(-rel);
            unsigned int rslot = (conv_write + ring_slots - (back % ring_slots)) % ring_slots;
            pv = arena[conv_ring_off + rslot * channels + c];
        }
        float term = __fmul_rn(pv, arena[w_off + c * k + j]);
        acc = (j == 0u) ? term : __fadd_rn(acc, term);
    }
    if (apply_silu) {
        float nx = fminf(fmaxf(-acc, -88.0f), 88.0f);
        acc = acc / (1.0f + expf(nx));
    }
    arena[out_off + i] = acc;

    unsigned int wslot = (conv_write + row) % ring_slots;
    arena[conv_ring_off + wslot * channels + c] = arena[x_off + row * channels + c];
}

// Fused GDN Q/K per-head L2-norm + head tiling + gate_g / beta preparation.
// Output packs [q_rep (s*nv*state) | k_rep (s*nv*state) | gate_g (align64(s*nv)) | beta].
extern "C" __global__ void qwen4_gdn_prep(
    float* arena,
    unsigned int conv_off,
    unsigned int alpha_off,
    unsigned int beta_off,
    unsigned int ssm_a_off,
    unsigned int dt_bias_off,
    unsigned int pad_off,
    unsigned int out_off,
    unsigned int s,
    unsigned int nk,
    unsigned int nv,
    unsigned int state,
    unsigned int conv_dim,
    float eps,
    unsigned int has_pad
) {
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    __shared__ float smem[QWEN4_NORM_BLOCK];

    unsigned int s_nv_aligned = ((s * nv + 63u) >> 6u) << 6u;
    unsigned int q_out_off = out_off;
    unsigned int k_out_off = out_off + s * nv * state;
    unsigned int g_out_off = k_out_off + s * nv * state;
    unsigned int b_out_off = g_out_off + s_nv_aligned;
    unsigned int q_ctas = s * nk;

    if (blockIdx.x < 2u * q_ctas) {
        bool is_k = (blockIdx.x >= q_ctas);
        unsigned int bid = is_k ? (blockIdx.x - q_ctas) : blockIdx.x;
        unsigned int t = bid / nk;
        unsigned int kh = bid - t * nk;
        unsigned int factor = nv / nk;
        unsigned int in_base = conv_off + t * conv_dim + (is_k ? (nk * state) : 0u) + kh * state;
        unsigned int out_base = (is_k ? k_out_off : q_out_off) + t * nv * state;
        float n_inv = 1.0f / (float)state;

        float local_sum = 0.0f;
        for (unsigned int i = tid; i < state; i += bsz) {
            local_sum += arena[in_base + i];
        }
        float sum_x = qwen4_smem_sum(local_sum, smem, tid, bsz);
        __syncthreads();
        float mean = sum_x * n_inv;

        float local_sq = 0.0f;
        for (unsigned int i = tid; i < state; i += bsz) {
            float d = arena[in_base + i] - mean;
            local_sq += d * d;
        }
        float dev = qwen4_smem_sum(local_sq, smem, tid, bsz);
        float eps_n = eps / (float)state;
        float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps_n);
        float inv_sqrt_n = 1.0f / sqrtf((float)state);

        for (unsigned int i = tid; i < state; i += bsz) {
            float v = __fmul_rn(__fmul_rn(arena[in_base + i], inv_rms), inv_sqrt_n);
            for (unsigned int f = 0u; f < factor; ++f) {
                arena[out_base + (f * nk + kh) * state + i] = v;
            }
        }
        return;
    }

    unsigned int t = blockIdx.x - 2u * q_ctas;
    if (t >= s) return;
    float keep = has_pad ? arena[pad_off + t] : 1.0f;
    for (unsigned int i = tid; i < nv; i += bsz) {
        float biased = arena[alpha_off + t * nv + i] + arena[dt_bias_off + i];
        float sp = fmaxf(biased, 0.0f) + logf(1.0f + expf(-fabsf(biased)));
        float g = __fmul_rn(arena[ssm_a_off + i], sp);
        float b = 1.0f / (1.0f + expf(-arena[beta_off + t * nv + i]));
        if (has_pad) {
            g = __fmul_rn(g, keep);
            b = __fmul_rn(b, keep);
        }
        arena[g_out_off + t * nv + i] = g;
        arena[b_out_off + t * nv + i] = b;
    }
}

// Fused GDN output RMSNorm * gate(z) (sigmoid or silu).
extern "C" __global__ void qwen4_gdn_gated_rms_norm(
    float* arena,
    unsigned int scan_off,
    unsigned int z_off,
    unsigned int gamma_off,
    unsigned int out_off,
    unsigned int outer,
    unsigned int n,
    float eps,
    unsigned int use_sigmoid
) {
    unsigned int row = blockIdx.x;
    if (row >= outer) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int row_base = row * n;
    float n_inv = 1.0f / (float)n;
    __shared__ float smem[QWEN4_NORM_BLOCK];

    if (n <= QWEN4_NORM_BLOCK * 8u && bsz == QWEN4_NORM_BLOCK) {
        float xr[8];
        float local_sum = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < n) {
                float x = arena[scan_off + row_base + i];
                xr[k] = x;
                local_sum += x;
            }
        }
        float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

        float local_sq = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < n) {
                float diff = xr[k] - mean;
                local_sq += diff * diff;
            }
        }
        float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
        float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int i = tid + k * QWEN4_NORM_BLOCK;
            if (i < n) {
                float zv = arena[z_off + row_base + i];
                float nx = fminf(fmaxf(-zv, -88.0f), 88.0f);
                float g = use_sigmoid ? (1.0f / (1.0f + expf(nx))) : (zv / (1.0f + expf(nx)));
                arena[out_off + row_base + i] = xr[k] * inv_rms * arena[gamma_off + i] * g;
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (unsigned int i = tid; i < n; i += bsz) {
        local_sum += arena[scan_off + row_base + i];
    }
    float mean = qwen4_block_sum(local_sum, smem, tid, bsz) * n_inv;

    float local_sq = 0.0f;
    for (unsigned int i = tid; i < n; i += bsz) {
        float diff = arena[scan_off + row_base + i] - mean;
        local_sq += diff * diff;
    }
    float dev = qwen4_block_sum(local_sq, smem, tid, bsz);
    float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

    for (unsigned int i = tid; i < n; i += bsz) {
        float zv = arena[z_off + row_base + i];
        float nx = fminf(fmaxf(-zv, -88.0f), 88.0f);
        float g = use_sigmoid ? (1.0f / (1.0f + expf(nx))) : (zv / (1.0f + expf(nx)));
        arena[out_off + row_base + i] = arena[scan_off + row_base + i] * inv_rms * arena[gamma_off + i] * g;
    }
}

// Fused per-head RMSNorm + partial NeoX RoPE (head_dim <= 256, optional strided input).
extern "C" __global__ void qwen4_per_head_rms_rope(
    float* arena,
    unsigned int x_off,
    unsigned int gamma_off,
    unsigned int cos_off,
    unsigned int sin_off,
    unsigned int out_off,
    unsigned int seq,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int half,
    unsigned int rot_half,
    unsigned int in_row_stride,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= seq * heads || head_dim > QWEN4_NORM_BLOCK) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int t = row / heads;
    unsigned int in_base = x_off + row * in_row_stride;
    unsigned int out_base = out_off + row * head_dim;
    float n_inv = 1.0f / (float)head_dim;

    __shared__ float smem[QWEN4_NORM_BLOCK];
    __shared__ float x_sh[QWEN4_NORM_BLOCK];

    float val = (tid < head_dim) ? arena[in_base + tid] : 0.0f;
    float mean = qwen4_block_sum(val, smem, tid, bsz) * n_inv;
    float diff = (tid < head_dim) ? (val - mean) : 0.0f;
    float dev = qwen4_block_sum(diff * diff, smem, tid, bsz);
    float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);

    float xn = 0.0f;
    if (tid < head_dim) {
        xn = __fmul_rn(__fmul_rn(val, inv_rms), arena[gamma_off + tid]);
        x_sh[tid] = xn;
    }
    __syncthreads();

    if (tid < head_dim) {
        unsigned int n_rot = rot_half * 2u;
        float res = xn;
        if (tid < rot_half) {
            float c = arena[cos_off + t * half + tid];
            float s = arena[sin_off + t * half + tid];
            res = __fsub_rn(__fmul_rn(xn, c), __fmul_rn(x_sh[tid + rot_half], s));
        } else if (tid < n_rot) {
            unsigned int dl = tid - rot_half;
            float c = arena[cos_off + t * half + dl];
            float s = arena[sin_off + t * half + dl];
            res = __fadd_rn(__fmul_rn(xn, c), __fmul_rn(x_sh[dl], s));
        }
        arena[out_base + tid] = res;
    }
}

// DFlash2 grouped dynamic depthwise conv:
//   out[b, i, ch] = sum_{t=0..min(i, k-1)} (base[side, t, ch] + delta[b, i, side, t, ch/gsz]) * x[b, i - t, ch]
extern "C" __global__ void dflash_dyn_conv(
    float* arena,
    unsigned int x_off,
    unsigned int delta_off,
    unsigned int base_off,
    unsigned int out_off,
    unsigned int b,
    unsigned int s,
    unsigned int h,
    unsigned int k,
    unsigned int gsz,
    unsigned int side
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = b * s * h;
    if (idx >= total || k == 0u || gsz == 0u) return;
    unsigned int ch = idx % h;
    unsigned int row = idx / h;
    unsigned int bi = row / s;
    unsigned int si = row - bi * s;
    unsigned int ng = h / gsz;
    unsigned int g = ch / gsz;
    unsigned int d_base = ((bi * s + si) * 2u + side) * (k * ng) + g;
    unsigned int b_base = side * (k * h) + ch;
    unsigned int x_base = x_off + bi * (s * h) + ch;
    unsigned int lim = (si + 1u < k) ? (si + 1u) : k;
    float w0 = arena[base_off + b_base] + arena[delta_off + d_base];
    float acc = w0 * arena[x_base + si * h];
    for (unsigned int tap = 1u; tap < lim; ++tap) {
        float w = arena[base_off + b_base + tap * h] + arena[delta_off + d_base + tap * ng];
        acc += w * arena[x_base + (si - tap) * h];
    }
    arena[out_off + idx] = acc;
}

// Packed FFN SwiGLU over [rows, 2 * inter] -> silu(gu[r, i]) * gu[r, inter + i].
extern "C" __global__ void dflash_swiglu_split(
    float* arena,
    unsigned int gu_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int inter
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * inter;
    if (idx >= total) return;
    unsigned int r = idx / inter;
    unsigned int col = idx - r * inter;
    unsigned int row_in = gu_off + r * (2u * inter);
    float g = arena[row_in + col];
    float u = arena[row_in + inter + col];
    arena[out_off + idx] = (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ void qwen4_conv_gdn_prep_finish(
    float* arena,
    unsigned int conv_out_off,
    unsigned int alpha_off,
    unsigned int beta_off,
    unsigned int ssm_a_off,
    unsigned int dt_bias_off,
    unsigned int pad_off,
    unsigned int prep_out_off,
    unsigned int s,
    unsigned int row,
    unsigned int blk,
    unsigned int tid,
    unsigned int nk,
    unsigned int nv,
    unsigned int state,
    unsigned int conv_dim,
    float eps,
    unsigned int has_pad,
    float conv_val,
    float* smem
) {
    unsigned int key_dim = nk * state;
    if (blk < 2u * nk) {
        float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
        float val = conv_val / (1.0f + expf(nx));
        float n_inv = 1.0f / (float)state;
        float inv_sqrt_n = rsqrtf((float)state);
        float mean = qwen4_block_sum(val, smem, tid, state) * n_inv;
        float diff = val - mean;
        float dev = qwen4_block_sum(diff * diff, smem, tid, state);
        float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps * n_inv);
        float normed = val * inv_rms * inv_sqrt_n;

        bool is_k = (blk >= nk);
        unsigned int kh = is_k ? (blk - nk) : blk;
        unsigned int factor = nv / nk;
        unsigned long long base = (unsigned long long)prep_out_off
            + (is_k ? (unsigned long long)(s * nv * state) : 0ull);
        for (unsigned int f = 0u; f < factor; ++f) {
            unsigned int vh = f * nk + kh;
            arena[base + (unsigned long long)(row * nv + vh) * state + tid] = normed;
        }
    } else if (blk < 2u * nk + nv) {
        float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
        float val = conv_val / (1.0f + expf(nx));
        unsigned int vh = blk - 2u * nk;
        arena[conv_out_off + (unsigned long long)row * conv_dim + 2u * key_dim + vh * state + tid] = val;
    } else {
        unsigned int s_nv_al = ((s * nv + 63u) / 64u) * 64u;
        unsigned long long g_base = (unsigned long long)prep_out_off + 2ull * (unsigned long long)s * nv * state;
        unsigned long long b_base = g_base + s_nv_al;
        for (unsigned int i = tid; i < nv; i += blockDim.x) {
            unsigned int idx = row * nv + i;
            float a = arena[alpha_off + idx] + arena[dt_bias_off + i];
            float sp = (a > 20.0f) ? a : log1pf(expf(a));
            float g_val = arena[ssm_a_off + i] * sp;
            float bv = arena[beta_off + idx];
            float nx = fminf(fmaxf(-bv, -88.0f), 88.0f);
            float b_val = 1.0f / (1.0f + expf(nx));
            if (has_pad != 0u) {
                float keep = arena[pad_off + row];
                g_val *= keep;
                b_val *= keep;
            }
            arena[g_base + idx] = g_val;
            arena[b_base + idx] = b_val;
        }
    }
}

// Fused non-ring carried conv1d + GDN prep for `seq == 1`, `k == 4`, `dilation == 1`, `state <= 256`.
// Grid: (2 * nk + nv + 1, 1, 1), Block: (state, 1, 1).
extern "C" __global__ void qwen4_carried_conv1d_gdn_prep(
    float* arena,
    unsigned int x_off,
    unsigned int state_off,
    unsigned int conv_w_off,
    unsigned int shift_off,
    unsigned int conv_out_off,
    unsigned int alpha_off,
    unsigned int beta_off,
    unsigned int ssm_a_off,
    unsigned int dt_bias_off,
    unsigned int pad_off,
    unsigned int prep_out_off,
    unsigned int nk,
    unsigned int nv,
    unsigned int state,
    unsigned int conv_dim,
    unsigned int k,
    unsigned int has_shift,
    unsigned int has_pad,
    float eps
) {
    unsigned int blk = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (tid >= state && blk < 2u * nk + nv) return;
    __shared__ float smem[QWEN4_NORM_BLOCK];

    float conv_val = 0.0f;
    if (blk < 2u * nk + nv) {
        unsigned int hist = k - 1u;
        unsigned int c = blk * state + tid;
        if (c < conv_dim) {
            for (unsigned int j = 0u; j < k; ++j) {
                unsigned int p_t = j;
                float pv = (p_t < hist)
                    ? arena[state_off + p_t * conv_dim + c]
                    : arena[x_off + c];
                float term = __fmul_rn(pv, arena[conv_w_off + c * k + j]);
                conv_val = (j == 0u) ? term : __fadd_rn(conv_val, term);
            }
            int sh = (has_shift != 0u) ? (int)rintf(arena[shift_off]) : 0;
            for (unsigned int t = 0u; t < hist; ++t) {
                int idx = 1 + (int)t + sh;
                if (idx < 0) idx = 0;
                if (idx > (int)hist) idx = (int)hist;
                unsigned int uidx = (unsigned int)idx;
                arena[conv_out_off + (1u + t) * conv_dim + c] = (uidx < hist)
                    ? arena[state_off + uidx * conv_dim + c]
                    : arena[x_off + c];
            }
        }
    }
    qwen4_conv_gdn_prep_finish(
        arena, conv_out_off, alpha_off, beta_off, ssm_a_off, dt_bias_off, pad_off, prep_out_off,
        1u, 0u, blk, tid, nk, nv, state, conv_dim, eps, has_pad, conv_val, smem
    );
}

// Fused ring-backed carried conv1d + GDN prep (`s <= 8`, `k == 4`, `dilation == 1`, `state <= 256`).
// Grid: (2 * nk + nv + 1, s, 1), Block: (state, 1, 1).
extern "C" __global__ void qwen4_carried_conv1d_ring_gdn_prep(
    float* arena,
    unsigned int x_off,
    unsigned int conv_ring_off,
    unsigned int conv_w_off,
    unsigned int ctrl_off,
    unsigned int conv_out_off,
    unsigned int alpha_off,
    unsigned int beta_off,
    unsigned int ssm_a_off,
    unsigned int dt_bias_off,
    unsigned int pad_off,
    unsigned int prep_out_off,
    unsigned int s,
    unsigned int nk,
    unsigned int nv,
    unsigned int state,
    unsigned int conv_dim,
    unsigned int k,
    unsigned int ring_slots,
    unsigned int has_pad,
    float eps
) {
    unsigned int blk = blockIdx.x;
    unsigned int row = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (row >= s || ring_slots == 0u) return;
    if (tid >= state && blk < 2u * nk + nv) return;
    __shared__ float smem[QWEN4_NORM_BLOCK];

    float conv_val = 0.0f;
    if (blk < 2u * nk + nv) {
        unsigned int hist = k - 1u;
        unsigned int conv_write = (unsigned int)arena[ctrl_off + 4u];
        unsigned int c = blk * state + tid;
        if (c < conv_dim) {
            for (unsigned int j = 0u; j < k; ++j) {
                unsigned int p_t = j + row;
                float pv;
                if (p_t < hist) {
                    unsigned int rel = hist - p_t;
                    unsigned int slot = (conv_write + ring_slots - (rel % ring_slots)) % ring_slots;
                    pv = arena[conv_ring_off + (unsigned long long)slot * conv_dim + c];
                } else {
                    pv = arena[x_off + (unsigned long long)(p_t - hist) * conv_dim + c];
                }
                float term = __fmul_rn(pv, arena[conv_w_off + c * k + j]);
                conv_val = (j == 0u) ? term : __fadd_rn(conv_val, term);
            }
            unsigned int w_slot = (conv_write + row) % ring_slots;
            arena[conv_ring_off + (unsigned long long)w_slot * conv_dim + c] =
                arena[x_off + (unsigned long long)row * conv_dim + c];
        }
    }
    qwen4_conv_gdn_prep_finish(
        arena, conv_out_off, alpha_off, beta_off, ssm_a_off, dt_bias_off, pad_off, prep_out_off,
        s, row, blk, tid, nk, nv, state, conv_dim, eps, has_pad, conv_val, smem
    );
}

// Fast skinny F32 GEMM C[m, n] = A[m, k] @ B[k, n] for 2 <= m <= 10, k % 32 == 0, n % 32 == 0.
// Grid: (n / 32, k_splits, 1), Block: (256, 1, 1) -> 8 float4 N-cols (32 cols) x 32 K-workers.
extern "C" __global__ void matmul_f32_skinny_splitk(
    float* arena,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int a_off,
    unsigned int b_off,
    unsigned int out_off,
    unsigned int k_splits
) {
    unsigned int tid = threadIdx.x;
    unsigned int ncol = tid & 7u;
    unsigned int kw = tid >> 3u;
    unsigned int j4 = blockIdx.x * 32u + ncol * 4u;
    if (j4 >= n || m == 0u || m > 10u) return;

    unsigned int split = blockIdx.y;
    unsigned int chunks = k >> 5u;
    unsigned int k0 = ((split * chunks) / k_splits) << 5u;
    unsigned int k1 = (((split + 1u) * chunks) / k_splits) << 5u;

    __shared__ float a_sh[10u * 32u];
    __shared__ float4 s_red[32u * 8u];
    float4 acc[10];
    #pragma unroll
    for (unsigned int r = 0u; r < 10u; ++r) {
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float* A = arena + a_off;
    const float* B = arena + b_off;
    unsigned int total_a4 = m * 8u;

    for (unsigned int kb = k0; kb < k1; kb += 32u) {
        if (tid < total_a4) {
            unsigned int ra = tid >> 3u;
            unsigned int ca = (tid & 7u) << 2u;
            *reinterpret_cast<float4*>(a_sh + ra * 32u + ca) =
                *reinterpret_cast<const float4*>(A + (unsigned long long)ra * k + (unsigned long long)(kb + ca));
        }
        __syncthreads();

        float4 bv = *reinterpret_cast<const float4*>(
            B + (unsigned long long)(kb + kw) * n + (unsigned long long)j4
        );
        #pragma unroll
        for (unsigned int r = 0u; r < 10u; ++r) {
            if (r < m) {
                float av = a_sh[r * 32u + kw];
                acc[r].x = fmaf(av, bv.x, acc[r].x);
                acc[r].y = fmaf(av, bv.y, acc[r].y);
                acc[r].z = fmaf(av, bv.z, acc[r].z);
                acc[r].w = fmaf(av, bv.w, acc[r].w);
            }
        }
        __syncthreads();
    }

    unsigned long long split_base = (unsigned long long)out_off + (unsigned long long)split * m * n;
    #pragma unroll
    for (unsigned int r = 0u; r < 10u; ++r) {
        if (r < m) {
            s_red[kw * 8u + ncol] = acc[r];
            __syncthreads();
            if (kw == 0u) {
                float4 sum = s_red[ncol];
                #pragma unroll
                for (unsigned int w = 1u; w < 32u; ++w) {
                    float4 v = s_red[w * 8u + ncol];
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
                *reinterpret_cast<float4*>(
                    arena + split_base + (unsigned long long)r * n + (unsigned long long)j4
                ) = sum;
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void matmul_f32_skinny_reduce(
    float* arena,
    unsigned int m,
    unsigned int n,
    unsigned int k_splits,
    unsigned int scratch_off,
    unsigned int c_off
) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total4 = (m * n) >> 2u;
    if (idx4 >= total4) return;
    unsigned int elem = idx4 << 2u;
    unsigned long long mn = (unsigned long long)m * n;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned int s = 0u; s < k_splits; ++s) {
        float4 v = *reinterpret_cast<const float4*>(
            arena + scratch_off + (unsigned long long)s * mn + (unsigned long long)elem
        );
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    *reinterpret_cast<float4*>(arena + c_off + (unsigned long long)elem) = sum;
}
