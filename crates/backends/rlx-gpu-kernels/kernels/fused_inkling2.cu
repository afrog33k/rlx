// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
// Portable CUDA + HIP fused elementwise/conv/clip kernels for Inkling-2.

extern "C" __global__ void rlx_causal_conv_residual(
    float* arena,
    unsigned int xx_off,
    unsigned int w_off,
    unsigned int dyn_off,
    unsigned int out_off,
    unsigned int t,
    unsigned int c,
    unsigned int k,
    unsigned int heads,
    unsigned int has_dyn,
    float scale
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = t * c;
    if (idx >= total) return;

    unsigned int ti = idx / c;
    unsigned int ci = idx - ti * c;
    float acc = arena[xx_off + (k - 1u + ti) * c + ci];
    for (unsigned int j = 0u; j < k; ++j) {
        acc += arena[xx_off + (j + ti) * c + ci] * arena[w_off + j * c + ci];
    }
    if (has_dyn != 0u) {
        unsigned int hd = c / heads;
        unsigned int h = ci / hd;
        unsigned int dbase = dyn_off + (ti * heads + h) * k;
        for (unsigned int lag = 0u; lag < k; ++lag) {
            unsigned int back = k - 1u - lag;
            acc += arena[xx_off + (back + ti) * c + ci] * arena[dbase + lag];
        }
    }
    arena[out_off + idx] = acc * scale;
}

extern "C" __global__ void rlx_l2_row_clip(
    float* arena,
    unsigned int x_off,
    unsigned int scale_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int d,
    unsigned int heads,
    unsigned int has_scale,
    float thr,
    float eps
) {
    __shared__ float smem[64];
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    unsigned int tid = threadIdx.x;

    unsigned int xbase = x_off + r * d;
    unsigned int obase = out_off + r * d;
    unsigned int head = (heads > 0u) ? (r % heads) : 0u;
    unsigned int sbase = scale_off + head * d;

    float partial = 0.0f;
    for (unsigned int c = tid; c < d; c += 64u) {
        float v = arena[xbase + c];
        if (has_scale != 0u) {
            v *= arena[sbase + c];
        }
        partial += v * v;
    }
    smem[tid] = partial;
    __syncthreads();

    for (unsigned int s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    float denom = sqrtf(smem[0]) + eps;
    float factor = thr / denom;
    if (factor > 1.0f) factor = 1.0f;

    for (unsigned int c = tid; c < d; c += 64u) {
        float v = arena[xbase + c];
        if (has_scale != 0u) {
            v *= arena[sbase + c];
        }
        arena[obase + c] = v * factor;
    }
}

extern "C" __global__ void rlx_softcap_swiglu(
    float* arena,
    unsigned int y_off,
    unsigned int out_off,
    unsigned int rows,
    unsigned int inter,
    float gate_cap,
    float up_cap
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * inter;
    if (idx >= total) return;

    unsigned int r = idx / inter;
    unsigned int j = idx - r * inter;
    unsigned int row_base = y_off + r * (2u * inter);
    float g = arena[row_base + j];
    float u = arena[row_base + inter + j];
    float inv_g = 1.0f / gate_cap;
    float inv_u = 1.0f / up_cap;
    float a = tanhf(g * inv_g) * gate_cap;
    float b = tanhf(u * inv_u) * up_cap;
    float sig = 1.0f / (1.0f + expf(-g));
    arena[out_off + idx] = a * sig * b;
}

extern "C" __global__ void rlx_tanh_gate_blend(
    float* arena,
    unsigned int cur_off,
    unsigned int msg_off,
    unsigned int forget_off,
    unsigned int gain_off,
    unsigned int out_off,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float cur = arena[cur_off + i];
    float msg = arena[msg_off + i];
    float f = tanhf(arena[forget_off + i]);
    float g = tanhf(arena[gain_off + i]);
    arena[out_off + i] = cur - f * cur + g * msg;
}
