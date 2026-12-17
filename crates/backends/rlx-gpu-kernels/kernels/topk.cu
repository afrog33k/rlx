// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Top-K indices along the last axis, sorted (value descending, ties to the
// smaller index — torch.topk(largest=True, sorted=True)). Output: f32-encoded
// indices, shape [..., k].
//
// One block per row (launch: grid = outer, block = TOPK_BLOCK). Pass `s`
// picks, across the block, the best element ranked after pick `s - 1` in that
// strict total order, so nothing but the previous pick is tracked:
// O(k · inner / TOPK_BLOCK) per thread. (One thread per row, re-checking all
// previous picks for every element, took 4.5 s for k = 10 over 10 rows of
// 1.2 M.) The Metal and wgpu kernels have the same layout.

#define TOPK_BLOCK 256
#define TOPK_NONE 0xffffffffu

extern "C" __global__ void topk(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int k,
    unsigned int in_off,
    unsigned int out_off
) {
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int row = blockIdx.x;
    if (row >= outer) return; // uniform across the block
    const unsigned int t = threadIdx.x;
    const float* src = arena + in_off + (size_t)row * inner;
    float* dst = arena + out_off + (size_t)row * k;

    for (unsigned int s = 0; s < k; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (unsigned int j = t; j < inner; j += TOPK_BLOCK) {
            float v = src[j];
            bool after = s == 0 || v < pv || (v == pv && j > pi);
            if (after && (besti == TOPK_NONE || v > best)) {
                best = v;
                besti = j;
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            // k > inner leaves no candidate: index 0, as the serial kernel wrote.
            dst[s] = bi[0] == TOPK_NONE ? 0.0f : (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        __syncthreads();
    }
}

// Two-stage split Top-K for few rows (`outer <= 16`) and large `inner` (`>= 32768`):
// Stage 1 finds each split's top-k `(val, idx)` pairs (`grid = (splits, outer)`).
extern "C" __global__ void topk_split_part1(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int k,
    unsigned int in_off,
    unsigned int scratch_off,
    unsigned int splits
) {
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int s_id = blockIdx.x;
    const unsigned int row = blockIdx.y;
    if (row >= outer || s_id >= splits) return;
    const unsigned int t = threadIdx.x;
    const unsigned int chunk = (inner + splits - 1u) / splits;
    const unsigned int e_start = s_id * chunk;
    const unsigned int e_end = (e_start + chunk < inner) ? (e_start + chunk) : inner;
    const float* src = arena + in_off + (size_t)row * inner;
    const size_t sc_base = (size_t)scratch_off + ((size_t)row * splits + s_id) * k * 2u;

    for (unsigned int s = 0; s < k; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (unsigned int j = e_start + t; j < e_end; j += TOPK_BLOCK) {
            float v = src[j];
            bool after = s == 0 || v < pv || (v == pv && j > pi);
            if (after && (besti == TOPK_NONE || v > best)) {
                best = v;
                besti = j;
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            pv = bv[0];
            pi = bi[0];
            arena[sc_base + (size_t)s * 2u] = pv;
            reinterpret_cast<unsigned int*>(arena)[sc_base + (size_t)s * 2u + 1u] = pi;
        }
        __syncthreads();
    }
}

// Stage 2 merges `splits * k` candidates per row (`grid = (outer, 1, 1)`).
extern "C" __global__ void topk_split_part2(
    float* arena,
    unsigned int outer,
    unsigned int k,
    unsigned int scratch_off,
    unsigned int out_off,
    unsigned int total_cands
) {
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int row = blockIdx.x;
    if (row >= outer) return;
    const unsigned int t = threadIdx.x;
    const size_t sc_base = (size_t)scratch_off + (size_t)row * total_cands * 2u;
    float* dst = arena + out_off + (size_t)row * k;

    for (unsigned int s = 0; s < k; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (unsigned int c = t; c < total_cands; c += TOPK_BLOCK) {
            unsigned int idx = reinterpret_cast<const unsigned int*>(arena)[sc_base + (size_t)c * 2u + 1u];
            if (idx != TOPK_NONE) {
                float v = arena[sc_base + (size_t)c * 2u];
                bool after = s == 0 || v < pv || (v == pv && idx > pi);
                if (after && (besti == TOPK_NONE || v > best || (v == best && idx < besti))) {
                    best = v;
                    besti = idx;
                }
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            dst[s] = bi[0] == TOPK_NONE ? 0.0f : (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        __syncthreads();
    }
}
