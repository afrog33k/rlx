// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Argmax along the last axis. Output is f32-encoded index per row.

extern "C" __global__ void argmax(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off,
    unsigned int out_off
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outer || inner == 0) return;
    unsigned int base = in_off + row * inner;
    float best_v = arena[base];
    unsigned int best_i = 0;
    for (unsigned int i = 1; i < inner; ++i) {
        float v = arena[base + i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    arena[out_off + row] = (float)best_i;
}

extern "C" __global__ void argmax_block(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off,
    unsigned int out_off
) {
    unsigned int row = blockIdx.x;
    if (row >= outer || inner == 0u) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    unsigned int base = in_off + row * inner;

    float best_v = -3.4028235e38f;
    unsigned int best_i = 0xFFFFFFFFu;
    for (unsigned int i = tid; i < inner; i += bsz) {
        float v = arena[base + i];
        if (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float s_val[256];
    __shared__ unsigned int s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (unsigned int s_off = bsz >> 1; s_off > 0u; s_off >>= 1) {
        if (tid < s_off) {
            float v2 = s_val[tid + s_off];
            unsigned int i2 = s_idx[tid + s_off];
            if (i2 != 0xFFFFFFFFu &&
                (s_idx[tid] == 0xFFFFFFFFu || v2 > s_val[tid] || (v2 == s_val[tid] && i2 < s_idx[tid]))) {
                s_val[tid] = v2;
                s_idx[tid] = i2;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + row] = (float)(s_idx[0] == 0xFFFFFFFFu ? 0u : s_idx[0]);
    }
}
