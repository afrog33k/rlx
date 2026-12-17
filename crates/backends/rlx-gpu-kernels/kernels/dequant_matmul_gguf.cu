// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0
// Fused GGUF K-quant dequant + GEMV (decode, m == 1).
// Mirrors rlx-vulkan/shaders/dequant_matmul.comp and rlx-cpu gguf_matmul_bt.
//
// Schemes: 0 = Q4_K (256 elems / 144 B), 2 = Q6_K (256 / 210 B), 20 = Q8_0,
// 24 = Q1_0 (128 elems / 18 B) — Bonsai-27B decode path.

// 64-bit weight-base index: packed 27B arenas exceed 4 GiB, so a u32
// `w_word + (rel>>2)` truncates and the GEMV reads the wrong bytes.
// Portable full-lane shuffle mask. HIP static_asserts that the mask is a
// 64-BIT integer (AMD wavefronts are 64 lanes), so the CUDA-idiomatic
// `0xFFFFFFFFu` fails to compile under hipRTC with
// "The mask must be a 64-bit integer" — which kept this whole translation
// unit, and therefore the fused GEMV, off ROCm entirely.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFFFFFFFFFull
typedef _Float16 rlx_half8 __attribute__((ext_vector_type(8)));
typedef float rlx_float8 __attribute__((ext_vector_type(8)));
#else
#include <cuda_fp16.h>
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFu
#endif

static __constant__ int kvalues_iq4nl_d[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __constant__ float kvalues_nvfp4_d[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static __constant__ float k_ue4m3_lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 480.0f
};

__device__ __forceinline__ unsigned int rd_byte(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    return (w >> ((rel & 3ull) * 8ull)) & 0xFFu;
}

__device__ __forceinline__ float rd_f16(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    unsigned int h = (w >> ((unsigned int)(rel & 3ull) * 8u)) & 0xFFFFu;
    unsigned int sign = (h >> 15u) & 1u;
    unsigned int exp = (h >> 10u) & 0x1Fu;
    unsigned int mant = (unsigned int)h & 0x3FFu;
    float v;
    if (exp == 0u) {
        v = (float)mant / 1024.0f * exp2f(-14.0f);
    } else if (exp == 31u) {
        v = (mant == 0u) ? __int_as_float(0x7f800000) : 0.0f;
    } else {
        v = (1.0f + (float)mant / 1024.0f) * exp2f((float)((int)exp - 15));
    }
    return (sign != 0u) ? -v : v;
}

// Neumaier compensated sum — same scheme as matmul_bt.cu `precise`.
// Plain f32 reduction on Q1_0 (coarse ±d weights) can flip near-tie argmaxes
// vs dequant+matmul / Metal / CPU.
__device__ __forceinline__ void neumaier_add(float& acc, float& comp, float x) {
    float s = acc + x;
    float err = (fabsf(acc) >= fabsf(x)) ? ((acc - s) + x) : ((x - s) + acc);
    acc = s;
    comp += err;
}

__device__ __forceinline__ int sx8(unsigned int b) {
    return (int)b - 256 * (int)((b >> 7u) & 1u);
}

__device__ __forceinline__ void scale_min_k4(
    const float* arena,
    unsigned long long w_word,
    unsigned int j,
    unsigned long long sc_base,
    unsigned int& sc,
    unsigned int& mn
) {
    if (j < 4u) {
        sc = rd_byte(arena, w_word, sc_base + (unsigned long long)j) & 63u;
        mn = rd_byte(arena, w_word, sc_base + (unsigned long long)(j + 4u)) & 63u;
    } else {
        unsigned int a = rd_byte(arena, w_word, sc_base + (unsigned long long)(j + 4u));
        sc = (a & 0x0Fu) | ((rd_byte(arena, w_word, sc_base + (unsigned long long)(j - 4u)) >> 6u) << 4u);
        mn = (a >> 4u) | ((rd_byte(arena, w_word, sc_base + (unsigned long long)j) >> 6u) << 4u);
    }
}

extern "C" __global__ void dequant_matmul_gguf(
    float* arena,
    unsigned int n,
    unsigned int k,
    unsigned int x_off,
    unsigned int w_byte_off,
    unsigned int out_off,
    unsigned int scheme_id
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    unsigned long long w_word = (unsigned long long)(w_byte_off / 4u);
    float acc = 0.0f;
    float comp = 0.0f;

    // Q1_0: 128 elems / 18 bytes — fuse dequant into the dot (no local slab).
    if (scheme_id == 24u) {
        unsigned int blocks_per_row = k / 128u;
        for (unsigned int r = 0u; r < blocks_per_row; r++) {
            unsigned long long base =
                ((unsigned long long)j * (unsigned long long)blocks_per_row + (unsigned long long)r)
                * 18ull;
            float d = rd_f16(arena, w_word, base);
            float neg_d = -d;
            unsigned int xb = x_off + r * 128u;
            #pragma unroll 4
            for (unsigned int byte = 0u; byte < 16u; byte++) {
                unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
                #pragma unroll
                for (unsigned int bit = 0u; bit < 8u; bit++) {
                    float w = ((qs >> bit) & 1u) ? d : neg_d;
                    float p = arena[xb + byte * 8u + bit] * w;
                    float e = __fmaf_rn(arena[xb + byte * 8u + bit], w, -p);
                    neumaier_add(acc, comp, p);
                    comp += e;
                }
            }
        }
        arena[out_off + j] = acc + comp;
        return;
    }

    unsigned int blocks_per_row = k / 256u;
    unsigned int block_bytes = (scheme_id == 0u) ? 144u : 210u;
    float blk[256];

    for (unsigned int r = 0u; r < blocks_per_row; r++) {
        unsigned int gbi = j * blocks_per_row + r;
        unsigned int base = gbi * block_bytes;

        if (scheme_id == 0u) {
            float d = rd_f16(arena, w_word, base);
            float dmin = rd_f16(arena, w_word, base + 2u);
            unsigned int sc_base = base + 4u;
            unsigned int qs_base = base + 16u;
            unsigned int out_i = 0u;
            unsigned int is = 0u;
            for (unsigned int jj = 0u; jj < 8u; jj += 2u) {
                unsigned int sc0, m0, sc1, m1;
                scale_min_k4(arena, w_word, jj, sc_base, sc0, m0);
                scale_min_k4(arena, w_word, jj + 1u, sc_base, sc1, m1);
                float d0 = d * (float)sc0;
                float m0f = dmin * (float)m0;
                float d1 = d * (float)sc1;
                float m1f = dmin * (float)m1;
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int q = rd_byte(arena, w_word, qs_base + is + l);
                    blk[out_i++] = d0 * (float)(q & 0x0Fu) - m0f;
                }
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int q = rd_byte(arena, w_word, qs_base + is + l);
                    blk[out_i++] = d1 * (float)(q >> 4u) - m1f;
                }
                is += 32u;
            }
        } else {
            unsigned int ql_base = base;
            unsigned int qh_base = base + 128u;
            unsigned int sc_base = base + 192u;
            float d = rd_f16(arena, w_word, base + 208u);
            for (unsigned int h = 0u; h < 2u; h++) {
                unsigned int dst_base = h * 128u;
                unsigned int ql_off = h * 64u;
                unsigned int qh_off = h * 32u;
                unsigned int sc_off = h * 8u;
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int isb = l / 16u;
                    unsigned int qhb = rd_byte(arena, w_word, qh_base + qh_off + l);
                    unsigned int lo0 = rd_byte(arena, w_word, ql_base + ql_off + l);
                    unsigned int lo1 = rd_byte(arena, w_word, ql_base + ql_off + l + 32u);
                    int q1 = (int)((lo0 & 0x0Fu) | ((qhb & 3u) << 4u)) - 32;
                    int q2 = (int)((lo1 & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                    int q3 = (int)((lo0 >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                    int q4 = (int)((lo1 >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                    blk[dst_base + l] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb)) * (float)q1;
                    blk[dst_base + l + 32u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 2u)) * (float)q2;
                    blk[dst_base + l + 64u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 4u)) * (float)q3;
                    blk[dst_base + l + 96u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 6u)) * (float)q4;
                }
            }
        }

        unsigned int xb = x_off + r * 256u;
        for (unsigned int t = 0u; t < 256u; t++) {
            acc += arena[xb + t] * blk[t];
        }
    }

    arena[out_off + j] = acc;
}


// Cooperative Q1_0 GEMV: one block per output row, threads split weight blocks.
// Uses 64-bit offsets so packed arenas >4 GiB address correctly.
// Compensated (Neumaier) accumulation matches matmul_bt precise / Metal
// dequant+matmul so decode argmaxes stay on the Metal token path.
extern "C" __global__ void dequant_matmul_gguf_q1_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 128ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 18ull;
        float d = rd_f16(arena, w_word, base);
        float neg_d = -d;
        unsigned long long xb = x_off + r * 128ull;
        #pragma unroll 4
        for (unsigned int byte = 0u; byte < 16u; byte++) {
            unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
            #pragma unroll
            for (unsigned int bit = 0u; bit < 8u; bit++) {
                float w = ((qs >> bit) & 1u) ? d : neg_d;
                float xv = arena[xb + (unsigned long long)(byte * 8u + bit)];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
            }
        }
    }

    // Tree-reduce (acc, comp) pairs — fold compensation after each add.
    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative Q2_0 GEMV (PrismML Ternary-Bonsai / Doses AI Pestle factors).
// One block per output row; threads split the k/128 blocks. Fusing dequant
// into the dot is what makes this worth having: the scratch path materializes
// the whole [n, k] weight as f32 first, which for Pestle's 248320-row lm_head
// is a 5.1 GiB slab that will not fit beside the packed weights on a 16 GiB
// card. Block layout: f16 scale + 32 bytes of 2-bit codes, value = (q-1)*d.
// Neumaier-compensated accumulation + tree reduce, matching the Q1_0 path.
extern "C" __global__ void dequant_matmul_gguf_q2_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 128ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 34ull;
        float d = rd_f16(arena, w_word, base);
        unsigned long long xb = x_off + r * 128ull;
        #pragma unroll 4
        for (unsigned int byte = 0u; byte < 32u; byte++) {
            unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
            #pragma unroll
            for (unsigned int c = 0u; c < 4u; c++) {
                float w = (float)((int)((qs >> (2u * c)) & 3u) - 1) * d;
                float xv = arena[xb + (unsigned long long)(byte * 4u + c)];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
            }
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative G8_0 GEMV (Doses AI Pestle `token_embd` / lm_head). 32 elements
// per block / 16 bytes: four **bf16** scales, one per group of 8, then 8 bytes
// of 2-bit codes; value = (q-1)*bf16(d[j/8]). The per-group-of-8 scale is the
// whole point of the format — a single block-wide scale reads as garbage.
extern "C" __global__ void dequant_matmul_gguf_g8_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 32ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 16ull;
        unsigned long long xb = x_off + r * 32ull;
        #pragma unroll
        for (unsigned int g = 0u; g < 4u; g++) {
            // bf16 = the top 16 bits of an f32.
            unsigned int lo = rd_byte(arena, w_word, base + (unsigned long long)(g * 2u));
            unsigned int hi = rd_byte(arena, w_word, base + (unsigned long long)(g * 2u + 1u));
            float d = __uint_as_float((lo | (hi << 8u)) << 16u);
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int e = g * 8u + t;
                unsigned int qs = rd_byte(arena, w_word, base + 8ull + (unsigned long long)(e >> 2u));
                float w = (float)((int)((qs >> (2u * (e & 3u))) & 3u) - 1) * d;
                float xv = arena[xb + (unsigned long long)e];
                float p = xv * w;
                float er = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += er;
            }
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative Q4_K GEMV: one block per output row, threads split the k/256
// super-blocks (contiguous in the row-major weight → coalesced loads, unlike
// the one-thread-per-row `dequant_matmul_gguf` whose 32 lanes each stride a
// whole row). Dequant is fused into the dot on-the-fly (no `float blk[256]`
// local slab → no local-memory spill). Neumaier-compensated accumulation +
// tree reduce, matching the Q1_0 path — tighter than the plain-f32 `acc +=`
// of the scalar kernel, so decode argmaxes stay on the reference token path.
// 64-bit offsets for packed arenas > 4 GiB. Block size ≤ 256 (smem sizing).
extern "C" __global__ void dequant_matmul_gguf_q4k_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 256ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 144ull;
        float d = rd_f16(arena, w_word, base);
        float dmin = rd_f16(arena, w_word, base + 2ull);
        unsigned long long sc_base = base + 4ull; // within-tensor byte off
        unsigned long long qs_base = base + 16ull;
        unsigned long long xb = x_off + r * 256ull;
        unsigned int out_i = 0u;
        unsigned int is = 0u;
        for (unsigned int jj = 0u; jj < 8u; jj += 2u) {
            unsigned int sc0, m0, sc1, m1;
            scale_min_k4(arena, w_word, jj, sc_base, sc0, m0);
            scale_min_k4(arena, w_word, jj + 1u, sc_base, sc1, m1);
            float d0 = d * (float)sc0;
            float m0f = dmin * (float)m0;
            float d1 = d * (float)sc1;
            float m1f = dmin * (float)m1;
            for (unsigned int l = 0u; l < 32u; l++) {
                unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(is + l));
                float w = d0 * (float)(q & 0x0Fu) - m0f;
                float xv = arena[xb + (unsigned long long)out_i];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
                out_i++;
            }
            for (unsigned int l = 0u; l < 32u; l++) {
                unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(is + l));
                float w = d1 * (float)(q >> 4u) - m1f;
                float xv = arena[xb + (unsigned long long)out_i];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
                out_i++;
            }
            is += 32u;
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Warp-per-row Q4_K GEMV: one WARP (32 lanes) per output row; the 32 lanes
// split the 256 elements of each super-block (strided -> coalesced x + qs loads),
// so occupancy stays full at small k (k=1024 -> 4 super-blocks/row would leave
// the block-per-row `..._q4k_gemv` kernel with only 4 active lanes of 128).
// Same fused dequant math + per-lane Neumaier accumulation; warp-shuffle reduce.
// One thread block holds `blockDim.x / 32` output rows.
extern "C" __global__ void dequant_matmul_gguf_q4k_gemv_warp(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    const unsigned int WARP = 32u;
    unsigned int warps_per_block = blockDim.x / WARP;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_id = threadIdx.x >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * warps_per_block + warp_id;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 256ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = 0ull; r < blocks_per_row; r++) {
        unsigned long long base = (j * blocks_per_row + r) * 144ull;
        float d = rd_f16(arena, w_word, base);
        float dmin = rd_f16(arena, w_word, base + 2ull);
        unsigned long long sc_base = base + 4ull;
        unsigned long long qs_base = base + 16ull;
        unsigned long long xb = x_off + r * 256ull;
        // lane strides the 256 elements: oi = lane, lane+32, ... (8 per lane).
        for (unsigned int oi = lane; oi < 256u; oi += WARP) {
            unsigned int pair = oi >> 6u;      // 0..3 (which 64-elem low/high pair)
            unsigned int wp = oi & 63u;        // 0..63 within the pair
            unsigned int hi = wp >> 5u;        // 0 = low nibble, 1 = high nibble
            unsigned int l = wp & 31u;         // 0..31 byte index within sub-block
            unsigned int sub = pair * 2u + hi; // 0..7 sub-block (scale/min index)
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sub, sc_base, sc, mn);
            unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(pair * 32u + l));
            unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
            float w = d * (float)sc * (float)nib - dmin * (float)mn;
            float xv = arena[xb + (unsigned long long)oi];
            float p = xv * w;
            float e = __fmaf_rn(xv, w, -p);
            neumaier_add(acc, comp, p);
            comp += e;
        }
    }

    // Warp-shuffle reduce acc and comp separately, then combine (mirrors the
    // block kernel's smem_acc[0] + smem_comp[0]).
    for (unsigned int off = WARP >> 1u; off > 0u; off >>= 1u) {
        acc += __shfl_down_sync(RLX_SHFL_ALL_LANES, acc, off);
        comp += __shfl_down_sync(RLX_SHFL_ALL_LANES, comp, off);
    }
    if (lane == 0u) {
        arena[out_off + j] = acc + comp;
    }
}

// 8 bytes from tensor byte `rel` at any alignment: three word loads (not
// eight `rd_byte`s), returned as two little-endian words.
__device__ __forceinline__ void rd8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel,
    unsigned int& lo,
    unsigned int& hi
) {
    unsigned long long w = w_word + (rel >> 2ull);
    unsigned int a = __float_as_uint(arena[w]);
    unsigned int b = __float_as_uint(arena[w + 1ull]);
    unsigned int sh = (unsigned int)(rel & 3ull) * 8u;
    if (sh == 0u) {
        lo = a;
        hi = b;
        return;
    }
    unsigned int c = __float_as_uint(arena[w + 2ull]);
    lo = (a >> sh) | (b << (32u - sh));
    hi = (b >> sh) | (c << (32u - sh));
}

// f16 at tensor byte `rel`, by bits: normals and zero exactly, the rest
// through `rd_f16`. No `exp2f` on the common path.
__device__ __forceinline__ float rd_f16_bits(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    unsigned int h = (w >> ((unsigned int)(rel & 3ull) * 8u)) & 0xFFFFu;
    unsigned int exp = (h >> 10u) & 0x1Fu;
    if (exp == 0u || exp == 31u) {
        return ((h & 0x7FFFu) == 0u) ? __uint_as_float((h & 0x8000u) << 16u)
                                      : rd_f16(arena, w_word, rel);
    }
    return __uint_as_float(((h & 0x8000u) << 16u) | ((exp + 112u) << 23u) | ((h & 0x3FFu) << 13u));
}

// Accumulate `x · w` over 8 consecutive weights of a GGUF row from element
// `e0` (a multiple of 8, so all 8 share one scale group): the block's scales
// decode once per chunk, not per element. `row_base` = the row's first byte.
// Q8_0 (20): 32 elems / 34 B, f16 d then 32 i8. Q4_K (0): 256 / 144 B.
// Q5_K (1): 256 / 176 B, Q4_K's layout plus a 32-byte plane of fifth bits.
// Q6_K (2): 256 / 210 B. Same decode as the scalar `dequant_matmul_gguf`
// above and rlx-gguf.
// The 8 weights at elements `e0..e0+8` of the row at `row_base`, decoded.
// One OCP FP8 code to f32 by building its bits — exact, no exp2: E4M3
// (`Fp8E4m3B128`; only S.1111.111 is NaN) or E5M2 (`Fp8E5m2B128`; IEEE-like
// inf / NaN at exponent 31), like the CPU codec.
__device__ __forceinline__ float fp8_dec(unsigned int c, bool e5) {
    float v;
    if (e5) {
        unsigned int e = (c >> 2u) & 31u, m = c & 3u;
        v = (e == 0u) ? (float)m * 1.52587890625e-05f
            : (e == 31u) ? __uint_as_float(m == 0u ? 0x7F800000u : 0x7FC00000u)
            : __uint_as_float(((e + 112u) << 23u) | (m << 21u));
    } else {
        unsigned int e = (c >> 3u) & 15u, m = c & 7u;
        v = (e == 0u) ? (float)m * 0.001953125f
            : __uint_as_float(((e + 120u) << 23u) | (m << 20u));
        if ((c & 0x7Fu) == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    }
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ void gguf_load8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned int scheme_id,
    unsigned long long e0,
    float w[8]
) {
    if (scheme_id == 30u || scheme_id == 31u) {
        // Fp8E4m3B128 / Fp8E5m2B128: f32 scale | 128 codes (132 bytes / 128 elems).
        bool e5 = scheme_id == 31u;
        unsigned long long base = row_base + (e0 >> 7ull) * 132ull;
        unsigned int sb, unused, q0, q1;
        rd8(arena, w_word, base, sb, unused);
        float d = __uint_as_float(sb);
        rd8(arena, w_word, base + 4ull + (e0 & 127ull), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            w[t] = fp8_dec(b, e5) * d;
        }
    } else if (scheme_id == 20u) {
        unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
        float d = rd_f16_bits(arena, w_word, base);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            w[t] = d * (float)sx8(b);
        }
    } else if (scheme_id <= 1u) {
        unsigned int q5 = scheme_id;
        unsigned int oi = (unsigned int)(e0 & 255ull);
        unsigned long long base = row_base + (e0 >> 8ull) * (q5 ? 176ull : 144ull);
        unsigned int pair = oi >> 6u;
        unsigned int hi = (oi >> 5u) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int sc, mn;
        scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
        float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
        float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
        unsigned int q0, q1, h0 = 0u, h1 = 0u;
        rd8(arena, w_word, base + (q5 ? 48ull : 16ull) + (unsigned long long)(pair * 32u + l0), q0, q1);
        if (q5) {
            rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
        }
        unsigned int bit = pair * 2u + hi;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int sh = (t & 3u) * 8u;
            unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
            unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
            if (q5) {
                unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
                nib += ((qh >> bit) & 1u) << 4u;
            }
            w[t] = dl * (float)nib - ml;
        }
    } else if (scheme_id == 7u) {
        // IQ4_XS: 256 elems / 136 B: f16 d | u16 scales_h | u8 scales_l[4] | u8 qs[128].
        unsigned int oi = (unsigned int)(e0 & 255ull);
        unsigned long long base = row_base + (e0 >> 8ull) * 136ull;
        float d = rd_f16_bits(arena, w_word, base);
        unsigned int ib = oi >> 5u;
        unsigned int hi_nib = (oi >> 4u) & 1u;
        unsigned int l0 = oi & 15u;
        unsigned int sh_b0 = rd_byte(arena, w_word, base + 2ull);
        unsigned int sh_b1 = rd_byte(arena, w_word, base + 3ull);
        unsigned int scales_h = sh_b0 | (sh_b1 << 8u);
        unsigned int sl_byte = rd_byte(arena, w_word, base + 4ull + (unsigned long long)(ib >> 1u));
        unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0xFu;
        unsigned int hi_s = (scales_h >> (2u * ib)) & 0x3u;
        float dl = d * (float)((int)(lo | (hi_s << 4u)) - 32);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 8ull + (unsigned long long)(ib * 16u + l0), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int q = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            unsigned int nib = hi_nib ? (q >> 4u) : (q & 0x0Fu);
            w[t] = dl * (float)kvalues_iq4nl_d[nib];
        }
    } else if (scheme_id == 11u) {
        // NVFP4: 64 elems / 36 B: 4 UE4M3 scales + 32 nibble bytes.
        unsigned int oi = (unsigned int)(e0 & 63ull);
        unsigned long long base = row_base + (e0 >> 6ull) * 36ull;
        unsigned int sb = oi >> 4u;
        unsigned int hi_nib = (oi >> 3u) & 1u;
        unsigned int e = rd_byte(arena, w_word, base + (unsigned long long)sb);
        float s = k_ue4m3_lut[e & 0xFFu];
        unsigned int q0, q1;
        rd8(arena, w_word, base + 4ull + (unsigned long long)(sb * 8u), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int q = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            unsigned int nib = hi_nib ? (q >> 4u) : (q & 0x0Fu);
            w[t] = s * kvalues_nvfp4_d[nib];
        }
    } else {
        // Q6_K: two halves of 128; in each, four runs of 32 (`quad`).
        unsigned int oi = (unsigned int)(e0 & 255ull);
        unsigned long long base = row_base + (e0 >> 8ull) * 210ull;
        unsigned int h = oi >> 7u;
        unsigned int quad = (oi >> 5u) & 3u;
        unsigned int l0 = oi & 31u;
        float dl = rd_f16_bits(arena, w_word, base + 208ull)
            * (float)sx8(rd_byte(arena, w_word, base + 192ull + (unsigned long long)(h * 8u + (l0 >> 4u) + quad * 2u)));
        unsigned int l0w, l1w, h0w, h1w;
        rd8(arena, w_word, base + (unsigned long long)(h * 64u + l0 + (quad & 1u) * 32u), l0w, l1w);
        rd8(arena, w_word, base + 128ull + (unsigned long long)(h * 32u + l0), h0w, h1w);
        unsigned int lo_shift = (quad >> 1u) * 4u;
        unsigned int qh_shift = quad * 2u;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int sh = (t & 3u) * 8u;
            unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
            unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
            int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
            w[t] = dl * (float)q;
        }
    }
}

// `x[e0..e0+8] · w`, compensated into `acc` / `comp`. Where `x` is 16-byte
// aligned (`x4`) the 8 values come in two vector loads rather than eight:
// the same values, so the same sums.
__device__ __forceinline__ void gguf_acc8(
    const float* w,
    const float* x,
    unsigned long long e0,
    float& acc,
    float& comp,
    bool x4 = false
) {
    float xs[8];
    if (x4) {
        float4 a = *reinterpret_cast<const float4*>(x + e0);
        float4 b = *reinterpret_cast<const float4*>(x + e0 + 4ull);
        xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;
        xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;
    } else {
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            xs[t] = x[e0 + t];
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        float xv = xs[t];
        float p = xv * w[t];
        float er = __fmaf_rn(xv, w[t], -p);
        neumaier_add(acc, comp, p);
        comp += er;
    }
}

__device__ __forceinline__ void gguf_dot8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned int scheme_id,
    unsigned long long e0,
    const float* x,
    float& acc,
    float& comp
) {
    float w[8];
    gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
    gguf_acc8(w, x, e0, acc, comp);
}

// The compensated sum of one output row's 32 lanes (an aligned group of 32
// threads), at its first lane: the pairwise tree lane i += lane i + s for
// s = 16 … 1, each pair merged Neumaier-style. Register shuffles (width 32,
// so a 64-lane wavefront holds two rows) instead of shared memory: the old
// form paid five block-wide barriers per row, a second set for each further
// activation row, and that — not the weight bytes — set a 3584×1024 Q8_0
// GEMV at ~30 GB/s on a 780M. Same pairs in the same order, so the same bits.
__device__ __forceinline__ float row32_sum(float acc, float comp) {
    #pragma unroll
    for (unsigned int s = 16u; s > 0u; s >>= 1u) {
        float a2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, acc, s, 32);
        float c2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, comp, s, 32);
        float ssum = acc + a2;
        float err = (fabsf(acc) >= fabsf(a2)) ? ((acc - ssum) + a2) : ((a2 - ssum) + acc);
        acc = ssum;
        comp = comp + c2 + err;
    }
    return acc + comp;
}

// Decode GEMV (m == 1) for Q8_0 / Q4_K / Q5_K / Q6_K / FP8-B128: 32 threads per output
// row, `blockDim.x / 32` rows per block, each thread taking chunks of 8
// consecutive elements — every thread works at any k (the block-strided
// kernels leave all but k/256 of 128 threads idle at k = 1024), and one
// block-wide reduction serves several rows. Neumaier accumulation and tree
// reduce as in the kernels above. Needs k % 8 == 0; block size ≤ 256 and a
// multiple of 32 (smem sizing). Launch ceil(n / (blockDim.x / 32)) blocks.
__device__ __forceinline__ unsigned long long gguf_row_bytes(
    unsigned int scheme_id,
    unsigned long long k
) {
    if (scheme_id == 20u) return (k / 32ull) * 34ull;
    if (scheme_id == 11u) return (k / 64ull) * 36ull;
    if (scheme_id == 30u || scheme_id == 31u) return (k / 128ull) * 132ull;
    if (scheme_id == 7u) return (k / 256ull) * 136ull;
    if (scheme_id == 0u) return (k / 256ull) * 144ull;
    if (scheme_id == 1u) return (k / 256ull) * 176ull;
    return (k / 256ull) * 210ull;
}

extern "C" __global__ void dequant_matmul_gguf_gemv_elem(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int scheme_id
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = gguf_row_bytes(scheme_id, k);
    float acc = 0.0f;
    float comp = 0.0f;
    // No early return: every thread reaches the barriers below.
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            gguf_acc8(w, arena + x_off, e0, acc, comp, x4);
        }
    }
    // Every lane of a row shuffles (a row is all in or all out of range).
    float sum = row32_sum(acc, comp);
    if (lane == 0u && j < n) {
        arena[out_off + j] = sum;
    }
}

// `dequant_matmul_gguf_gemv_elem` for `m` (≤ 8) activation rows at once, a
// speculative verify step's: each weight chunk is decoded once and dotted with
// every row. A row's sums run in the m = 1 kernel's order, so each output row
// is that kernel's bit for bit.
#define GGUF_GEMV_MAX_ROWS 8u
extern "C" __global__ void dequant_matmul_gguf_gemv_rows(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int scheme_id
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = gguf_row_bytes(scheme_id, k);
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    float comp[GGUF_GEMV_MAX_ROWS] = {0.0f};
    // No early return: every thread reaches the barriers below.
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        // Row r's x starts r·k floats on: aligned for every row when k % 4 == 0.
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    gguf_acc8(w, arena + x_off + r * k, e0, acc[r], comp[r], x4);
                }
            }
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum(acc[r], comp[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}

// Capture-safe routed MoE GGUF GEMV: each blockIdx.y picks its own expert row
// `eid = (unsigned int)arena[idx_off + r]` without host sync or D2H sort.
__device__ __forceinline__ unsigned int u32_div_fast(unsigned int a, unsigned int d) {
    if (d <= 1u) return a;
    if ((d & (d - 1u)) == 0u) return a >> (__ffs((int)d) - 1);
    return a / d;
}

__device__ __forceinline__ unsigned int u32_strided_idx(
    unsigned int r,
    unsigned int width,
    unsigned int stride
) {
    if (width <= 1u || width == stride) return r;
    if ((width & (width - 1u)) == 0u) {
        unsigned int q = r >> (__ffs((int)width) - 1);
        unsigned int rem = r & (width - 1u);
        return q * stride + rem;
    }
    return (r / width) * stride + (r % width);
}

__device__ __forceinline__ void routed_generic_impl(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned int scheme_id,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = gguf_row_bytes(scheme_id, k);
    unsigned long long expert_bytes = n * row_bytes;
    float acc = 0.0f;
    float comp = 0.0f;
    if (j < n && eid < num_experts) {
        unsigned long long row_base = eid * expert_bytes + j * row_bytes;
        unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
        const float* x_row = arena + x_off + (unsigned long long)xr * k;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            gguf_acc8(w, x_row, e0, acc, comp, x4);
        }
    }
    float sum = row32_sum(acc, comp);
    if (lane == 0u && j < n) {
        arena[out_off + r * n + j] = (eid < num_experts) ? sum : 0.0f;
    }
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned int scheme_id
) {
    routed_generic_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off, scheme_id,
        1ull, 1ull, 1ull
    );
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned int scheme_id,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    routed_generic_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off, scheme_id,
        x_row_div, idx_width, idx_row_stride
    );
}

// ── Fast scheme-specialized FP32 decode GEMV & routed MoE kernels ─────────────
// Plain FP32 fmaf accumulation + warp shuffle (no Neumaier compensation, no
// runtime scheme switch inside the loop, shared-memory LUT for IQ4_XS, aligned
// 32-bit loads where block stride is a multiple of 4). Disabled cleanly with
// RLX_GGUF_PRECISE=1 or RLX_ROCM_PARITY=1.

__device__ __forceinline__ float f16_bits_to_f32(unsigned int h) {
    unsigned int sign = (h >> 15u) & 1u;
    unsigned int exp = (h >> 10u) & 0x1Fu;
    unsigned int mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign << 31u);
        float v = (float)mant * (1.0f / 1024.0f) * exp2f(-14.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        float v = (mant == 0u) ? __int_as_float(0x7f800000) : 0.0f;
        return sign ? -v : v;
    }
    return __uint_as_float((sign << 31u) | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ float row32_sum_fast(float acc) {
    #pragma unroll
    for (unsigned int s = 16u; s > 0u; s >>= 1u) {
        acc += __shfl_down_sync(RLX_SHFL_ALL_LANES, acc, s, 32);
    }
    return acc;
}

__device__ __forceinline__ void load_x8(
    const float* x,
    unsigned long long e0,
    bool x4,
    float xs[8]
) {
    if (x4) {
        float4 a = *reinterpret_cast<const float4*>(x + e0);
        float4 b = *reinterpret_cast<const float4*>(x + e0 + 4ull);
        xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;
        xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;
    } else {
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            xs[t] = x[e0 + t];
        }
    }
}

__device__ __forceinline__ void gguf_dot8_fast_q8_0(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* x,
    bool x4,
    float& acc
) {
    unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
    float d = rd_f16_bits(arena, w_word, base);
    unsigned int q0, q1;
    rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
    float xs[8];
    load_x8(x, e0, x4, xs);
    float sub = 0.0f;
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
        sub = fmaf(xs[t], (float)sx8(b), sub);
    }
    acc = fmaf(d, sub, acc);
}

__device__ __forceinline__ void gguf_dot8_fast_q6_k(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* x,
    bool x4,
    float& acc
) {
    unsigned int oi = (unsigned int)(e0 & 255ull);
    unsigned long long base = row_base + (e0 >> 8ull) * 210ull;
    unsigned int h = oi >> 7u;
    unsigned int quad = (oi >> 5u) & 3u;
    unsigned int l0 = oi & 31u;
    float dl = rd_f16_bits(arena, w_word, base + 208ull)
        * (float)sx8(rd_byte(arena, w_word, base + 192ull + (unsigned long long)(h * 8u + (l0 >> 4u) + quad * 2u)));
    unsigned int l0w, l1w, h0w, h1w;
    rd8(arena, w_word, base + (unsigned long long)(h * 64u + l0 + (quad & 1u) * 32u), l0w, l1w);
    rd8(arena, w_word, base + 128ull + (unsigned long long)(h * 32u + l0), h0w, h1w);
    unsigned int lo_shift = (quad >> 1u) * 4u;
    unsigned int qh_shift = quad * 2u;
    float xs[8];
    load_x8(x, e0, x4, xs);
    float sub = 0.0f;
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        unsigned int sh = (t & 3u) * 8u;
        unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
        unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
        int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
        sub = fmaf(xs[t], (float)q, sub);
    }
    acc = fmaf(dl, sub, acc);
}

__device__ __forceinline__ void gguf_dot8_fast_q4_k(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* x,
    bool x4,
    float& acc
) {
    unsigned int oi = (unsigned int)(e0 & 255ull);
    unsigned long long base = row_base + (e0 >> 8ull) * 144ull;
    unsigned int pair = oi >> 6u;
    unsigned int hi = (oi >> 5u) & 1u;
    unsigned int l0 = oi & 31u;
    unsigned int sc, mn;
    scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
    float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
    float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
    unsigned int q0, q1;
    rd8(arena, w_word, base + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
    float xs[8];
    load_x8(x, e0, x4, xs);
    float sub_q = 0.0f;
    float sub_x = 0.0f;
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
        unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
        sub_q = fmaf(xs[t], (float)nib, sub_q);
        sub_x += xs[t];
    }
    acc = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc));
}

__device__ __forceinline__ void gguf_dot8_fast_q5_k(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* x,
    bool x4,
    float& acc
) {
    unsigned int oi = (unsigned int)(e0 & 255ull);
    unsigned long long base = row_base + (e0 >> 8ull) * 176ull;
    unsigned int pair = oi >> 6u;
    unsigned int hi = (oi >> 5u) & 1u;
    unsigned int l0 = oi & 31u;
    unsigned int sc, mn;
    scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
    float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
    float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
    unsigned int q0, q1, h0, h1;
    rd8(arena, w_word, base + 48ull + (unsigned long long)(pair * 32u + l0), q0, q1);
    rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
    unsigned int bit = pair * 2u + hi;
    float xs[8];
    load_x8(x, e0, x4, xs);
    float sub_q = 0.0f;
    float sub_x = 0.0f;
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        unsigned int sh = (t & 3u) * 8u;
        unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
        unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
        unsigned int nib = (hi ? (q >> 4u) : (q & 0x0Fu)) + (((qh >> bit) & 1u) << 4u);
        sub_q = fmaf(xs[t], (float)nib, sub_q);
        sub_x += xs[t];
    }
    acc = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc));
}

// Caller MUST guarantee w_byte_off is 4-byte aligned and row_base is a multiple of 136.
__device__ __forceinline__ void gguf_dot8_fast_iq4_xs(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* x,
    bool x4,
    const float* s_lut,
    float& acc
) {
    unsigned int oi = (unsigned int)(e0 & 255ull);
    unsigned long long blk_w = w_word + (row_base >> 2ull) + (e0 >> 8ull) * 34ull;
    unsigned int hdr0 = __float_as_uint(arena[blk_w]);
    unsigned int hdr1 = __float_as_uint(arena[blk_w + 1ull]);
    float d = f16_bits_to_f32(hdr0 & 0xFFFFu);
    unsigned int scales_h = hdr0 >> 16u;
    unsigned int ib = oi >> 5u;
    unsigned int hi_nib = (oi >> 4u) & 1u;
    unsigned int l0 = oi & 15u;
    unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
    unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0xFu;
    unsigned int hi_s = (scales_h >> (2u * ib)) & 0x3u;
    float dl = d * (float)((int)(lo | (hi_s << 4u)) - 32);
    unsigned long long qw = blk_w + 2ull + (unsigned long long)(ib * 4u + (l0 >> 2u));
    unsigned int q0 = __float_as_uint(arena[qw]);
    unsigned int q1 = __float_as_uint(arena[qw + 1ull]);
    float xs[8];
    load_x8(x, e0, x4, xs);
    float sub = 0.0f;
    if (hi_nib) {
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
            sub = fmaf(xs[t], s_lut[q >> 4u], sub);
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
            sub = fmaf(xs[t + 4u], s_lut[q >> 4u], sub);
        }
    } else {
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
            sub = fmaf(xs[t], s_lut[q & 0x0Fu], sub);
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
            sub = fmaf(xs[t + 4u], s_lut[q & 0x0Fu], sub);
        }
    }
    acc = fmaf(dl, sub, acc);
}

extern "C" __global__ void dequant_matmul_gguf_gemv_q8_0(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned long long row_x_off = x_off + r * k;
    unsigned long long row_out_off = out_off + r * n;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (row_x_off & 3ull) == 0ull;
        const float* x = arena + row_x_off;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q8_0(arena, w_word, row_base, e0, x, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[row_out_off + j] = sum;
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_q6_k(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned long long row_x_off = x_off + r * k;
    unsigned long long row_out_off = out_off + r * n;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 210ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (row_x_off & 3ull) == 0ull;
        const float* x = arena + row_x_off;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q6_k(arena, w_word, row_base, e0, x, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[row_out_off + j] = sum;
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_q4_k(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned long long row_x_off = x_off + r * k;
    unsigned long long row_out_off = out_off + r * n;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 144ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (row_x_off & 3ull) == 0ull;
        const float* x = arena + row_x_off;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q4_k(arena, w_word, row_base, e0, x, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[row_out_off + j] = sum;
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_q5_k(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned long long row_x_off = x_off + r * k;
    unsigned long long row_out_off = out_off + r * n;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 176ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (row_x_off & 3ull) == 0ull;
        const float* x = arena + row_x_off;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q5_k(arena, w_word, row_base, e0, x, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[row_out_off + j] = sum;
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_iq4_xs(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();

    unsigned int lane = tid & 31u;
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned long long row_x_off = x_off + r * k;
    unsigned long long row_out_off = out_off + r * n;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (row_x_off & 3ull) == 0ull;
        const float* x = arena + row_x_off;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_iq4_xs(arena, w_word, row_base, e0, x, x4, s_iq4nl, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[row_out_off + j] = sum;
    }
}

__device__ __forceinline__ void routed_iq4_xs_impl(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride,
    const float* s_iq4nl
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int warps_per_cta = blockDim.x >> 5u;
    bool two_cols = ((unsigned long long)gridDim.x * (unsigned long long)warps_per_cta < n);
    unsigned long long j0 = two_cols
        ? ((unsigned long long)blockIdx.x * (unsigned long long)(warps_per_cta * 2u) + (unsigned long long)warp)
        : ((unsigned long long)blockIdx.x * (unsigned long long)warps_per_cta + (unsigned long long)warp);
    unsigned long long j1 = j0 + (unsigned long long)warps_per_cta;

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
    const float* x_global = arena + x_off + (unsigned long long)xr * k;

    __shared__ float x_sh[2048];
    bool x4_in = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    bool use_lds = (k <= 2048ull) && (eid < num_experts);
    if (use_lds) {
        if (x4_in) {
            unsigned int k4 = (unsigned int)(k >> 2ull);
            for (unsigned int idx4 = tid; idx4 < k4; idx4 += blockDim.x) {
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    reinterpret_cast<const float4*>(x_global)[idx4];
            }
        } else {
            for (unsigned int idx = tid; idx < (unsigned int)k; idx += blockDim.x) {
                x_sh[idx] = x_global[idx];
            }
        }
    }
    __syncthreads();

    const float* x_row = use_lds ? x_sh : x_global;
    bool x4 = use_lds || x4_in;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (eid < num_experts) {
        unsigned long long exp_base = eid * (n * row_bytes);
        if (two_cols && j1 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            unsigned long long rb1 = exp_base + j1 * row_bytes;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                gguf_dot8_fast_iq4_xs(arena, w_word, rb0, e0, x_row, x4, s_iq4nl, acc0);
                gguf_dot8_fast_iq4_xs(arena, w_word, rb1, e0, x_row, x4, s_iq4nl, acc1);
            }
        } else if (j0 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                gguf_dot8_fast_iq4_xs(arena, w_word, rb0, e0, x_row, x4, s_iq4nl, acc0);
            }
        }
    }
    float sum0 = row32_sum_fast(acc0);
    if (lane == 0u && j0 < n) {
        arena[out_off + r * n + j0] = (eid < num_experts) ? sum0 : 0.0f;
    }
    if (two_cols) {
        float sum1 = row32_sum_fast(acc1);
        if (lane == 0u && j1 < n) {
            arena[out_off + r * n + j1] = (eid < num_experts) ? sum1 : 0.0f;
        }
    }
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();
    routed_iq4_xs_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off,
        1ull, 1ull, 1ull, s_iq4nl
    );
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned int tid = threadIdx.x;
    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();
    routed_iq4_xs_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off,
        x_row_div, idx_width, idx_row_stride, s_iq4nl
    );
}

__device__ __forceinline__ void routed_q4_k_impl(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int warps_per_cta = blockDim.x >> 5u;
    bool two_cols = ((unsigned long long)gridDim.x * (unsigned long long)warps_per_cta < n);
    unsigned long long j0 = two_cols
        ? ((unsigned long long)blockIdx.x * (unsigned long long)(warps_per_cta * 2u) + (unsigned long long)warp)
        : ((unsigned long long)blockIdx.x * (unsigned long long)warps_per_cta + (unsigned long long)warp);
    unsigned long long j1 = j0 + (unsigned long long)warps_per_cta;

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 144ull;
    unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
    const float* x_global = arena + x_off + (unsigned long long)xr * k;

    __shared__ float x_sh[2048];
    bool x4_in = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    bool use_lds = (k <= 2048ull) && (eid < num_experts);
    if (use_lds) {
        if (x4_in) {
            unsigned int k4 = (unsigned int)(k >> 2ull);
            for (unsigned int idx4 = tid; idx4 < k4; idx4 += blockDim.x) {
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    reinterpret_cast<const float4*>(x_global)[idx4];
            }
        } else {
            for (unsigned int idx = tid; idx < (unsigned int)k; idx += blockDim.x) {
                x_sh[idx] = x_global[idx];
            }
        }
    }
    __syncthreads();

    const float* x_row = use_lds ? x_sh : x_global;
    bool x4 = use_lds || x4_in;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (eid < num_experts) {
        unsigned long long exp_base = eid * (n * row_bytes);
        if (two_cols && j1 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            unsigned long long rb1 = exp_base + j1 * row_bytes;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                gguf_dot8_fast_q4_k(arena, w_word, rb0, e0, x_row, x4, acc0);
                gguf_dot8_fast_q4_k(arena, w_word, rb1, e0, x_row, x4, acc1);
            }
        } else if (j0 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                gguf_dot8_fast_q4_k(arena, w_word, rb0, e0, x_row, x4, acc0);
            }
        }
    }
    float sum0 = row32_sum_fast(acc0);
    if (lane == 0u && j0 < n) {
        arena[out_off + r * n + j0] = (eid < num_experts) ? sum0 : 0.0f;
    }
    if (two_cols) {
        float sum1 = row32_sum_fast(acc1);
        if (lane == 0u && j1 < n) {
            arena[out_off + r * n + j1] = (eid < num_experts) ? sum1 : 0.0f;
        }
    }
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off
) {
    routed_q4_k_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off, 1ull, 1ull, 1ull
    );
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    routed_q4_k_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off,
        x_row_div, idx_width, idx_row_stride
    );
}

__device__ __forceinline__ void routed_q8_0_impl(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    float acc = 0.0f;
    if (j < n && eid < num_experts) {
        unsigned long long row_base = eid * (n * row_bytes) + j * row_bytes;
        unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
        const float* x_row = arena + x_off + (unsigned long long)xr * k;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q8_0(arena, w_word, row_base, e0, x_row, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[out_off + r * n + j] = (eid < num_experts) ? sum : 0.0f;
    }
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q8_0(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off
) {
    routed_q8_0_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off, 1ull, 1ull, 1ull
    );
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q8_0_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    routed_q8_0_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off,
        x_row_div, idx_width, idx_row_stride
    );
}

__device__ __forceinline__ void routed_q6_k_impl(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 210ull;
    float acc = 0.0f;
    if (j < n && eid < num_experts) {
        unsigned long long row_base = eid * (n * row_bytes) + j * row_bytes;
        unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
        const float* x_row = arena + x_off + (unsigned long long)xr * k;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            gguf_dot8_fast_q6_k(arena, w_word, row_base, e0, x_row, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u && j < n) {
        arena[out_off + r * n + j] = (eid < num_experts) ? sum : 0.0f;
    }
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q6_k(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off
) {
    routed_q6_k_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off, 1ull, 1ull, 1ull
    );
}

extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q6_k_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    routed_q6_k_impl(
        arena, m, n, k, num_experts, x_off, w_byte_off, idx_off, out_off,
        x_row_div, idx_width, idx_row_stride
    );
}

extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q8_0(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xs[t], qf[t], sub);
                    }
                    acc[r] = fmaf(d, sub, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q6_k_k256(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int warps_per_cta = blockDim.x >> 5u;
    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];
    unsigned int m_u = (unsigned int)m;
    unsigned int total_x = m_u * 256u;
    for (unsigned int idx = tid * 4u; idx < total_x; idx += blockDim.x * 4u) {
        float4 xv = *reinterpret_cast<const float4*>(arena + x_off + idx);
        *reinterpret_cast<float4*>(x_sh + idx) = xv;
    }
    __syncthreads();

    unsigned long long j0 = (unsigned long long)blockIdx.x * (unsigned long long)(warps_per_cta * 2u)
        + (unsigned long long)warp;
    unsigned long long j1 = j0 + (unsigned long long)warps_per_cta;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned int oi = lane * 8u;
    unsigned int h = oi >> 7u;
    unsigned int quad = (oi >> 5u) & 3u;
    unsigned int l0 = oi & 31u;
    unsigned int sc_off = 192u + h * 8u + (l0 >> 4u) + quad * 2u;
    unsigned int q_off = h * 64u + l0 + (quad & 1u) * 32u;
    unsigned int h_off = 128u + h * 32u + l0;
    unsigned int lo_shift = (quad >> 1u) * 4u;
    unsigned int qh_shift = quad * 2u;

    #pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
        unsigned long long j = (c == 0u) ? j0 : j1;
        float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
        if (j < n) {
            unsigned long long base = j * 210ull;
            float dl = rd_f16_bits(arena, w_word, base + 208ull)
                * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
            unsigned int l0w, l1w, h0w, h1w;
            rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
            rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                qf[t] = (float)q;
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + oi;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc[r] = fmaf(dl, sub, acc[r]);
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + oi;
                        float sub = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub = fmaf(xr[t], qf[t], sub);
                        }
                        acc[r] = fmaf(dl, sub, acc[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m_u) {
                float sum = row32_sum_fast(acc[r]);
                if (lane == 0u && j < n) {
                    arena[out_off + r * n + j] = sum;
                }
            }
        }
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q6_k(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 210ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned int oi = (unsigned int)(e0 & 255ull);
            unsigned long long base = row_base + (e0 >> 8ull) * 210ull;
            unsigned int h = oi >> 7u;
            unsigned int quad = (oi >> 5u) & 3u;
            unsigned int l0 = oi & 31u;
            float dl = rd_f16_bits(arena, w_word, base + 208ull)
                * (float)sx8(rd_byte(arena, w_word, base + 192ull + (unsigned long long)(h * 8u + (l0 >> 4u) + quad * 2u)));
            unsigned int l0w, l1w, h0w, h1w;
            rd8(arena, w_word, base + (unsigned long long)(h * 64u + l0 + (quad & 1u) * 32u), l0w, l1w);
            rd8(arena, w_word, base + 128ull + (unsigned long long)(h * 32u + l0), h0w, h1w);
            unsigned int lo_shift = (quad >> 1u) * 4u;
            unsigned int qh_shift = quad * 2u;
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                qf[t] = (float)q;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xs[t], qf[t], sub);
                    }
                    acc[r] = fmaf(dl, sub, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q4_k(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 144ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned int oi = (unsigned int)(e0 & 255ull);
            unsigned long long base = row_base + (e0 >> 8ull) * 144ull;
            unsigned int pair = oi >> 6u;
            unsigned int hi = (oi >> 5u) & 1u;
            unsigned int l0 = oi & 31u;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, base + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float nf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                nf[t] = (float)nib;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub_q = 0.0f;
                    float sub_x = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub_q = fmaf(xs[t], nf[t], sub_q);
                        sub_x += xs[t];
                    }
                    acc[r] = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc[r]));
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}

extern "C" __global__ void dequant_matmul_gguf_gemv_rows_iq4_xs(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();

    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned int oi = (unsigned int)(e0 & 255ull);
            unsigned long long blk_w = w_word + (row_base >> 2ull) + (e0 >> 8ull) * 34ull;
            unsigned int hdr0 = __float_as_uint(arena[blk_w]);
            unsigned int hdr1 = __float_as_uint(arena[blk_w + 1ull]);
            float d = f16_bits_to_f32(hdr0 & 0xFFFFu);
            unsigned int scales_h = hdr0 >> 16u;
            unsigned int ib = oi >> 5u;
            unsigned int hi_nib = (oi >> 4u) & 1u;
            unsigned int l0 = oi & 15u;
            unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
            unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0xFu;
            unsigned int hi_s = (scales_h >> (2u * ib)) & 0x3u;
            float dl = d * (float)((int)(lo | (hi_s << 4u)) - 32);
            unsigned long long qw = blk_w + 2ull + (unsigned long long)(ib * 4u + (l0 >> 2u));
            unsigned int q0 = __float_as_uint(arena[qw]);
            unsigned int q1 = __float_as_uint(arena[qw + 1ull]);
            float wv[8];
            if (hi_nib) {
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; t++) {
                    unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
                    wv[t] = s_iq4nl[q >> 4u];
                }
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; t++) {
                    unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
                    wv[t + 4u] = s_iq4nl[q >> 4u];
                }
            } else {
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; t++) {
                    unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
                    wv[t] = s_iq4nl[q & 0x0Fu];
                }
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; t++) {
                    unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
                    wv[t + 4u] = s_iq4nl[q & 0x0Fu];
                }
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xs[t], wv[t], sub);
                    }
                    acc[r] = fmaf(dl, sub, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}


extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q5_k(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 176ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned int oi = (unsigned int)(e0 & 255ull);
            unsigned long long base = row_base + (e0 >> 8ull) * 176ull;
            unsigned int pair = oi >> 6u;
            unsigned int hi = (oi >> 5u) & 1u;
            unsigned int l0 = oi & 31u;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
            unsigned int q0, q1, h0, h1;
            rd8(arena, w_word, base + 48ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
            unsigned int bit = pair * 2u + hi;
            float nf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
                unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
                unsigned int nib = (hi ? (q >> 4u) : (q & 0x0Fu)) + (((qh >> bit) & 1u) << 4u);
                nf[t] = (float)nib;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub_q = 0.0f;
                    float sub_x = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub_q = fmaf(xs[t], nf[t], sub_q);
                        sub_x += xs[t];
                    }
                    acc[r] = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc[r]));
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}

// One 256-thread (8-warp) CTA per output column `j = blockIdx.x` for low-N Q8_0 (`m=1`).
extern "C" __global__ void dequant_matmul_gguf_gemv_q8_0_col(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    float acc = 0.0f;
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull;
        const float* x = arena + x_off;
        for (unsigned long long e0 = (unsigned long long)(warp_id * 32u + lane) * 8ull; e0 < k; e0 += 2048ull) {
            gguf_dot8_fast_q8_0(arena, w_word, row_base, e0, x, x4, acc);
        }
    }
    float sum = row32_sum_fast(acc);
    __shared__ float s_red[8];
    if (lane == 0u) {
        s_red[warp_id] = sum;
    }
    __syncthreads();
    if (tid == 0u && j < n) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; w++) {
            total += s_red[w];
        }
        arena[out_off + j] = total;
    }
}

// One 256-thread (8-warp) CTA per output column `j = blockIdx.x` for low-N Q8_0 (`m <= 8`).
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q8_0_col(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)(warp_id * 32u + lane) * 8ull; e0 < k; e0 += 2048ull) {
            unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xs[t], qf[t], sub);
                    }
                    acc[r] = fmaf(d, sub, acc[r]);
                }
            }
        }
    }
    __shared__ float s_red[8 * GGUF_GEMV_MAX_ROWS];
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u) {
                s_red[warp_id * GGUF_GEMV_MAX_ROWS + r] = sum;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0u && lane < m && j < n) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; w++) {
            total += s_red[w * GGUF_GEMV_MAX_ROWS + lane];
        }
        arena[out_off + (unsigned long long)lane * n + j] = total;
    }
}

// 2-stage deterministic split-K Q8_0 (`m=1`), grid=(n, split_k, 1), block=(32, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_gemv_q8_0_splitk(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long scratch_f32_off,
    unsigned int split_k
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned int s_id = blockIdx.y;
    if (j >= n || s_id >= split_k) return;
    unsigned long long k_chunk = k / (unsigned long long)split_k;
    unsigned long long e_start = (unsigned long long)s_id * k_chunk;
    unsigned long long e_end = e_start + k_chunk;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    unsigned long long row_base = j * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull;
    const float* x = arena + x_off;
    float acc = 0.0f;
    for (unsigned long long e0 = e_start + (unsigned long long)lane * 8ull; e0 < e_end; e0 += 256ull) {
        gguf_dot8_fast_q8_0(arena, w_word, row_base, e0, x, x4, acc);
    }
    float sum = row32_sum_fast(acc);
    if (lane == 0u) {
        arena[scratch_f32_off + j * (unsigned long long)split_k + (unsigned long long)s_id] = sum;
    }
}

// 2-stage deterministic split-K Q8_0 (`m <= 8`), grid=(n, split_k, 1), block=(32, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q8_0_splitk(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long scratch_f32_off,
    unsigned int split_k
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned int s_id = blockIdx.y;
    if (j >= n || s_id >= split_k) return;
    unsigned long long k_chunk = k / (unsigned long long)split_k;
    unsigned long long e_start = (unsigned long long)s_id * k_chunk;
    unsigned long long e_end = e_start + k_chunk;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    unsigned long long row_base = j * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    for (unsigned long long e0 = e_start + (unsigned long long)lane * 8ull; e0 < e_end; e0 += 256ull) {
        unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
        float d = rd_f16_bits(arena, w_word, base);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
        float qf[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            qf[t] = (float)sx8(b);
        }
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m) {
                float xs[8];
                load_x8(arena + x_off + r * k, e0, x4, xs);
                float sub = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) {
                    sub = fmaf(xs[t], qf[t], sub);
                }
                acc[r] = fmaf(d, sub, acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u) {
                arena[scratch_f32_off + (j * (unsigned long long)split_k + (unsigned long long)s_id) * m + r] = sum;
            }
        }
    }
}

// Deterministic reduction for `split_k` partials (`grid=(n,1,1)`, `block=(32,1,1)`).
extern "C" __global__ void dequant_matmul_gguf_splitk_reduce(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long scratch_f32_off,
    unsigned long long out_off,
    unsigned int split_k
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    if (j >= n || lane >= m) return;
    unsigned long long base = j * (unsigned long long)split_k * m + (unsigned long long)lane;
    float sum = 0.0f;
    for (unsigned int s = 0u; s < split_k; s++) {
        sum += arena[scratch_f32_off + base + (unsigned long long)s * m];
    }
    arena[out_off + (unsigned long long)lane * n + j] = sum;
}

// ── Wave 4D-3: Fused Multi-Projection & SwiGLU GGUF Kernels ──────────────────

__device__ __forceinline__ void iq4_xs_unpack8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    const float* s_lut,
    float& dl_out,
    float wv_out[8]
) {
    unsigned int oi = (unsigned int)(e0 & 255ull);
    unsigned long long blk_w = w_word + (row_base >> 2ull) + (e0 >> 8ull) * 34ull;
    unsigned int hdr0 = __float_as_uint(arena[blk_w]);
    unsigned int hdr1 = __float_as_uint(arena[blk_w + 1ull]);
    float d = f16_bits_to_f32(hdr0 & 0xFFFFu);
    unsigned int scales_h = hdr0 >> 16u;
    unsigned int ib = oi >> 5u;
    unsigned int hi_nib = (oi >> 4u) & 1u;
    unsigned int l0 = oi & 15u;
    unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
    unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0xFu;
    unsigned int hi_s = (scales_h >> (2u * ib)) & 0x3u;
    dl_out = d * (float)((int)(lo | (hi_s << 4u)) - 32);
    unsigned long long qw = blk_w + 2ull + (unsigned long long)(ib * 4u + (l0 >> 2u));
    unsigned int q0 = __float_as_uint(arena[qw]);
    unsigned int q1 = __float_as_uint(arena[qw + 1ull]);
    if (hi_nib) {
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
            wv_out[t] = s_lut[q >> 4u];
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
            wv_out[t + 4u] = s_lut[q >> 4u];
        }
    } else {
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q0 >> (t * 8u)) & 0xFFu;
            wv_out[t] = s_lut[q & 0x0Fu];
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 4u; t++) {
            unsigned int q = (q1 >> (t * 8u)) & 0xFFu;
            wv_out[t + 4u] = s_lut[q & 0x0Fu];
        }
    }
}

// Fused routed MoE IQ4_XS gate + up + SwiGLU: reads `x_sh` and expert id ONCE.
// Grid: (ceil(n / 8), m, 1), Block: (256, 1, 1) (8 warps, 1 column per warp).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_gate_byte_off,
    unsigned long long w_up_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long wg_word = w_gate_byte_off / 4ull;
    unsigned long long wu_word = w_up_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
    const float* x_global = arena + x_off + (unsigned long long)xr * k;

    __shared__ float x_sh[2048];
    bool x4_in = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    bool use_lds = (k <= 2048ull) && (eid < num_experts);
    if (use_lds) {
        if (x4_in) {
            unsigned int k4 = (unsigned int)(k >> 2ull);
            for (unsigned int idx4 = tid; idx4 < k4; idx4 += blockDim.x) {
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    reinterpret_cast<const float4*>(x_global)[idx4];
            }
        } else {
            for (unsigned int idx = tid; idx < (unsigned int)k; idx += blockDim.x) {
                x_sh[idx] = x_global[idx];
            }
        }
    }
    __syncthreads();

    const float* x_row = use_lds ? x_sh : x_global;
    bool x4 = use_lds || x4_in;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (eid < num_experts && j < n) {
        unsigned long long rb = eid * (n * row_bytes) + j * row_bytes;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float xs[8];
            load_x8(x_row, e0, x4, xs);
            float dl_g, dl_u;
            float wv[8];
            iq4_xs_unpack8(arena, wg_word, rb, e0, s_iq4nl, dl_g, wv);
            float sub_g = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                sub_g = fmaf(xs[t], wv[t], sub_g);
            }
            acc_g = fmaf(dl_g, sub_g, acc_g);
            iq4_xs_unpack8(arena, wu_word, rb, e0, s_iq4nl, dl_u, wv);
            float sub_u = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                sub_u = fmaf(xs[t], wv[t], sub_u);
            }
            acc_u = fmaf(dl_u, sub_u, acc_u);
        }
    }
    float sum_g = row32_sum_fast(acc_g);
    float sum_u = row32_sum_fast(acc_u);
    if (lane == 0u && j < n) {
        float res = 0.0f;
        if (eid < num_experts) {
            res = (sum_g / (1.0f + expf(-sum_g))) * sum_u;
        }
        arena[out_off + r * n + j] = res;
    }
}

__device__ __forceinline__ void q8_0_unpack8_ride(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned long long e0,
    float& d,
    float (&w)[8]
) {
    unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
    d = rd_f16_bits(arena, w_word, base);
    unsigned int q0, q1;
    rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
        w[t] = (float)sx8(b);
    }
}

// Fused routed IQ4_XS gate+up+SwiGLU + shared-expert Q8_0 gate+up+SwiGLU (`blockIdx.y == m`), strided m=1..8.
// Grid: (ceil(max(n, sh_n) / 8), m + 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_gate_byte_off,
    unsigned long long w_up_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride,
    unsigned long long sh_n,
    unsigned long long sh_wg_byte_off,
    unsigned long long sh_wu_byte_off,
    unsigned long long sh_out_off
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    if (r == m) {
        if (j >= sh_n) return;
        unsigned int s_sh = (unsigned int)(m / ((x_row_div > 0ull) ? x_row_div : 1ull));
        if (s_sh == 0u) s_sh = 1u;
        unsigned long long swg_word = sh_wg_byte_off / 4ull;
        unsigned long long swu_word = sh_wu_byte_off / 4ull;
        unsigned long long sh_row_bytes = (k >> 5ull) * 34ull;
        unsigned long long sh_rb = j * sh_row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned int tok = 0u; tok < s_sh; ++tok) {
            const float* x_row = arena + x_off + (unsigned long long)tok * k;
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                float xs[8];
                load_x8(x_row, e0, x4, xs);
                float dl_g, dl_u;
                float wv[8];
                q8_0_unpack8_ride(arena, swg_word, sh_rb, e0, dl_g, wv);
                float sub_g = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) sub_g = fmaf(xs[t], wv[t], sub_g);
                acc_g = fmaf(dl_g, sub_g, acc_g);
                q8_0_unpack8_ride(arena, swu_word, sh_rb, e0, dl_u, wv);
                float sub_u = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) sub_u = fmaf(xs[t], wv[t], sub_u);
                acc_u = fmaf(dl_u, sub_u, acc_u);
            }
            float sg = row32_sum_fast(acc_g);
            float su = row32_sum_fast(acc_u);
            if (lane == 0u) {
                arena[sh_out_off + (unsigned long long)tok * sh_n + j] =
                    (sg / (1.0f + expf(-sg))) * su;
            }
        }
        return;
    }
    if (r >= m || j >= n) return;

    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long wg_word = w_gate_byte_off / 4ull;
    unsigned long long wu_word = w_up_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
    const float* x_global = arena + x_off + (unsigned long long)xr * k;

    __shared__ float x_sh[2048];
    bool x4_in = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    bool use_lds = (k <= 2048ull) && (eid < num_experts);
    if (use_lds) {
        if (x4_in) {
            unsigned int k4 = (unsigned int)(k >> 2ull);
            for (unsigned int idx4 = tid; idx4 < k4; idx4 += blockDim.x) {
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    reinterpret_cast<const float4*>(x_global)[idx4];
            }
        } else {
            for (unsigned int idx = tid; idx < (unsigned int)k; idx += blockDim.x) {
                x_sh[idx] = x_global[idx];
            }
        }
    }
    __syncthreads();

    const float* x_row = use_lds ? x_sh : x_global;
    bool x4 = use_lds || x4_in;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (eid < num_experts && j < n) {
        unsigned long long rb = eid * (n * row_bytes) + j * row_bytes;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float xs[8];
            load_x8(x_row, e0, x4, xs);
            float dl_g, dl_u;
            float wv[8];
            iq4_xs_unpack8(arena, wg_word, rb, e0, s_iq4nl, dl_g, wv);
            float sub_g = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                sub_g = fmaf(xs[t], wv[t], sub_g);
            }
            acc_g = fmaf(dl_g, sub_g, acc_g);
            iq4_xs_unpack8(arena, wu_word, rb, e0, s_iq4nl, dl_u, wv);
            float sub_u = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                sub_u = fmaf(xs[t], wv[t], sub_u);
            }
            acc_u = fmaf(dl_u, sub_u, acc_u);
        }
    }
    float sum_g = row32_sum_fast(acc_g);
    float sum_u = row32_sum_fast(acc_u);
    if (lane == 0u && j < n) {
        float res = 0.0f;
        if (eid < num_experts) {
            res = (sum_g / (1.0f + expf(-sum_g))) * sum_u;
        }
        arena[out_off + r * n + j] = res;
    }
}

// Low-N Q8_0 multi-projection CTA-per-col kernel (`m <= 8`, `1..=3` projections,
// optional `silu(v * silu_scale0)` on projection 0 when `silu_scale0 != 0.0f`).
extern "C" __global__ void dequant_matmul_gguf_q8_0_col_multi(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long n2,
    unsigned long long x_off,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off,
    float silu_scale0
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned long long total_n = n0 + n1 + n2;
    if (j >= total_n) return;

    unsigned long long w_byte_off;
    unsigned long long out_off;
    unsigned long long out_n;
    unsigned long long col;
    float s_scale = 0.0f;
    if (j < n0) {
        w_byte_off = w0_byte_off;
        out_off = out0_off;
        out_n = n0;
        col = j;
        s_scale = silu_scale0;
    } else if (j < n0 + n1) {
        w_byte_off = w1_byte_off;
        out_off = out1_off;
        out_n = n1;
        col = j - n0;
    } else {
        w_byte_off = w2_byte_off;
        out_off = out2_off;
        out_n = n2;
        col = j - n0 - n1;
    }

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    unsigned long long row_base = col * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    for (unsigned long long e0 = (unsigned long long)(warp_id * 32u + lane) * 8ull; e0 < k; e0 += 2048ull) {
        unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
        float d = rd_f16_bits(arena, w_word, base);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
        float qf[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            qf[t] = (float)sx8(b);
        }
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m) {
                float xs[8];
                load_x8(arena + x_off + r * k, e0, x4, xs);
                float sub = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) {
                    sub = fmaf(xs[t], qf[t], sub);
                }
                acc[r] = fmaf(d, sub, acc[r]);
            }
        }
    }
    __shared__ float s_red[8 * GGUF_GEMV_MAX_ROWS];
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u) {
                s_red[warp_id * GGUF_GEMV_MAX_ROWS + r] = sum;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0u && lane < m) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; w++) {
            total += s_red[w * GGUF_GEMV_MAX_ROWS + lane];
        }
        if (s_scale != 0.0f) {
            float v = total * s_scale;
            total = v / (1.0f + expf(-v));
        }
        arena[out_off + (unsigned long long)lane * out_n + col] = total;
    }
}

// Fused Q8_0 gate + up + SwiGLU CTA-per-col kernel (`m <= 8`).
extern "C" __global__ void dequant_matmul_gguf_q8_0_col_swiglu(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_gate_byte_off,
    unsigned long long w_up_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x;
    if (j >= n) return;
    unsigned long long wg_word = w_gate_byte_off / 4ull;
    unsigned long long wu_word = w_up_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    unsigned long long row_base = j * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    float acc_g[GGUF_GEMV_MAX_ROWS] = {0.0f};
    float acc_u[GGUF_GEMV_MAX_ROWS] = {0.0f};
    for (unsigned long long e0 = (unsigned long long)(warp_id * 32u + lane) * 8ull; e0 < k; e0 += 2048ull) {
        unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
        float dg = rd_f16_bits(arena, wg_word, base);
        float du = rd_f16_bits(arena, wu_word, base);
        unsigned int qg0, qg1, qu0, qu1;
        rd8(arena, wg_word, base + 2ull + (e0 & 31ull), qg0, qg1);
        rd8(arena, wu_word, base + 2ull + (e0 & 31ull), qu0, qu1);
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m) {
                float xs[8];
                load_x8(arena + x_off + r * k, e0, x4, xs);
                float sub_g = 0.0f;
                float sub_u = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) {
                    unsigned int bg = ((t < 4u) ? (qg0 >> (t * 8u)) : (qg1 >> ((t - 4u) * 8u))) & 0xFFu;
                    unsigned int bu = ((t < 4u) ? (qu0 >> (t * 8u)) : (qu1 >> ((t - 4u) * 8u))) & 0xFFu;
                    sub_g = fmaf(xs[t], (float)sx8(bg), sub_g);
                    sub_u = fmaf(xs[t], (float)sx8(bu), sub_u);
                }
                acc_g[r] = fmaf(dg, sub_g, acc_g[r]);
                acc_u[r] = fmaf(du, sub_u, acc_u[r]);
            }
        }
    }
    __shared__ float s_red_g[8 * GGUF_GEMV_MAX_ROWS];
    __shared__ float s_red_u[8 * GGUF_GEMV_MAX_ROWS];
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sg = row32_sum_fast(acc_g[r]);
            float su = row32_sum_fast(acc_u[r]);
            if (lane == 0u) {
                s_red_g[warp_id * GGUF_GEMV_MAX_ROWS + r] = sg;
                s_red_u[warp_id * GGUF_GEMV_MAX_ROWS + r] = su;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0u && lane < m) {
        float tg = 0.0f;
        float tu = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; w++) {
            tg += s_red_g[w * GGUF_GEMV_MAX_ROWS + lane];
            tu += s_red_u[w * GGUF_GEMV_MAX_ROWS + lane];
        }
        arena[out_off + (unsigned long long)lane * n + j] = (tg / (1.0f + expf(-tg))) * tu;
    }
}

// Warp-per-column Q8_0 multi-projection kernel (`m <= 8`, `1..=3` projections).
extern "C" __global__ void dequant_matmul_gguf_q8_0_multi(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long n2,
    unsigned long long x_off,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long total_n = n0 + n1 + n2;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    unsigned long long out_off = out0_off;
    unsigned long long out_n = n0;
    unsigned long long col = j;
    if (j < total_n) {
        unsigned long long w_byte_off;
        if (j < n0) {
            w_byte_off = w0_byte_off;
        } else if (j < n0 + n1) {
            w_byte_off = w1_byte_off;
            out_off = out1_off;
            out_n = n1;
            col = j - n0;
        } else {
            w_byte_off = w2_byte_off;
            out_off = out2_off;
            out_n = n2;
            col = j - n0 - n1;
        }
        unsigned long long w_word = w_byte_off / 4ull;
        unsigned long long row_bytes = (k / 32ull) * 34ull;
        unsigned long long row_base = col * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xs[t], qf[t], sub);
                    }
                    acc[r] = fmaf(d, sub, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < total_n) {
                arena[out_off + r * out_n + col] = sum;
            }
        }
    }
}
// Warp-per-column Q5_K multi-projection kernel (`m <= 8`, `1..=3` projections).
extern "C" __global__ void dequant_matmul_gguf_q5_k_multi(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long n2,
    unsigned long long x_off,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long total_n = n0 + n1 + n2;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    unsigned long long out_off = out0_off;
    unsigned long long out_n = n0;
    unsigned long long col = j;
    if (j < total_n) {
        unsigned long long w_byte_off;
        if (j < n0) {
            w_byte_off = w0_byte_off;
        } else if (j < n0 + n1) {
            w_byte_off = w1_byte_off;
            out_off = out1_off;
            out_n = n1;
            col = j - n0;
        } else {
            w_byte_off = w2_byte_off;
            out_off = out2_off;
            out_n = n2;
            col = j - n0 - n1;
        }
        unsigned long long w_word = w_byte_off / 4ull;
        unsigned long long row_bytes = (k / 256ull) * 176ull;
        unsigned long long row_base = col * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            unsigned int oi = (unsigned int)(e0 & 255ull);
            unsigned long long base = row_base + (e0 >> 8ull) * 176ull;
            unsigned int pair = oi >> 6u;
            unsigned int hi = (oi >> 5u) & 1u;
            unsigned int l0 = oi & 31u;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, pair * 2u + hi, base + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
            unsigned int q0, q1, h0, h1;
            rd8(arena, w_word, base + 48ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
            unsigned int bit = pair * 2u + hi;
            float nf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
                unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
                unsigned int nib = (hi ? (q >> 4u) : (q & 0x0Fu)) + (((qh >> bit) & 1u) << 4u);
                nf[t] = (float)nib;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    float xs[8];
                    load_x8(arena + x_off + r * k, e0, x4, xs);
                    float sub_q = 0.0f;
                    float sub_x = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub_q = fmaf(xs[t], nf[t], sub_q);
                        sub_x += xs[t];
                    }
                    acc[r] = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc[r]));
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < total_n) {
                arena[out_off + r * out_n + col] = sum;
            }
        }
    }
}

// Right-sized 2 KiB LDS Q4_K routed MoE kernel for k == 512, two_cols (16 cols/CTA).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_k512_strided(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long idx_width,
    unsigned long long idx_row_stride
) {
    unsigned long long r = (unsigned long long)blockIdx.y;
    if (r >= m) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)warp;
    unsigned long long j1 = j0 + 8ull;

    unsigned int idx_pos = u32_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 288ull; // (512 / 256) * 144
    unsigned int xr = u32_div_fast((unsigned int)r, (unsigned int)x_row_div);
    const float* x_global = arena + x_off + (unsigned long long)xr * k;

    __shared__ float x_sh[512];
    if (eid < num_experts) {
        if ((x_off & 3ull) == 0ull) {
            if (tid < 128u) {
                reinterpret_cast<float4*>(x_sh)[tid] =
                    reinterpret_cast<const float4*>(x_global)[tid];
            }
        } else {
            for (unsigned int idx = tid; idx < 512u; idx += blockDim.x) {
                x_sh[idx] = x_global[idx];
            }
        }
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (eid < num_experts) {
        float xs0[8], xs1[8];
        load_x8(x_sh, (unsigned long long)lane * 8ull, true, xs0);
        load_x8(x_sh, 256ull + (unsigned long long)lane * 8ull, true, xs1);

        unsigned int oi = lane * 8u;
        unsigned int pair = oi >> 6u;
        unsigned int hi = (oi >> 5u) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int sc_idx = pair * 2u + hi;
        unsigned long long exp_base = eid * (n * row_bytes);

        float sum_x0 = 0.0f;
        float sum_x1 = 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            sum_x0 += xs0[t];
            sum_x1 += xs1[t];
        }

        if (j0 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            // Block 0 (e0 = lane * 8)
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb0 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb0) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb0 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb0 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            acc0 = fmaf(dl, sub_q, fmaf(-ml, sum_x0, acc0));
            // Block 1 (e0 = 256 + lane * 8)
            unsigned long long b1 = rb0 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            acc0 = fmaf(dl, sub_q, fmaf(-ml, sum_x1, acc0));
        }
        if (j1 < n) {
            unsigned long long rb1 = exp_base + j1 * row_bytes;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb1 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb1) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb1 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            acc1 = fmaf(dl, sub_q, fmaf(-ml, sum_x0, acc1));
            unsigned long long b1 = rb1 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            acc1 = fmaf(dl, sub_q, fmaf(-ml, sum_x1, acc1));
        }
    }
    float sum0 = row32_sum_fast(acc0);
    if (lane == 0u && j0 < n) {
        arena[out_off + r * n + j0] = (eid < num_experts) ? sum0 : 0.0f;
    }
    float sum1 = row32_sum_fast(acc1);
    if (lane == 0u && j1 < n) {
        arena[out_off + r * n + j1] = (eid < num_experts) ? sum1 : 0.0f;
    }
}

// 256-tiled LDS few-row Q8_0 GEMV (m <= 8, k % 256 == 0, 2 cols/warp = 16 cols/CTA).
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q8_0_tiled(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;
    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];

    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)warp;
    unsigned long long j1 = j0 + 8ull;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    unsigned long long rb0 = j0 * row_bytes;
    unsigned long long rb1 = j1 * row_bytes;

    float acc0[GGUF_GEMV_MAX_ROWS] = {0.0f};
    float acc1[GGUF_GEMV_MAX_ROWS] = {0.0f};
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    unsigned int total_x = m_u * 256u;

    for (unsigned long long k_base = 0ull; k_base < k; k_base += 256ull) {
        if (x4) {
            unsigned int total4 = m_u * 64u;
            for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
                unsigned int r = idx4 >> 6u;
                unsigned int c4 = idx4 & 63u;
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    *reinterpret_cast<const float4*>(arena + x_off + (unsigned long long)r * k + k_base + (unsigned long long)(c4 * 4u));
            }
        } else {
            for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
                unsigned int r = idx >> 8u;
                unsigned int c = idx & 255u;
                x_sh[idx] = arena[x_off + (unsigned long long)r * k + k_base + (unsigned long long)c];
            }
        }
        __syncthreads();

        unsigned long long e0 = k_base + (unsigned long long)lane * 8ull;
        if (j0 < n) {
            unsigned long long base = rb0 + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + lane * 8u;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc0[r] = fmaf(d, sub, acc0[r]);
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + lane * 8u;
                        float sub = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub = fmaf(xr[t], qf[t], sub);
                        }
                        acc0[r] = fmaf(d, sub, acc0[r]);
                    }
                }
            }
        }
        if (j1 < n) {
            unsigned long long base = rb1 + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + lane * 8u;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc1[r] = fmaf(d, sub, acc1[r]);
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + lane * 8u;
                        float sub = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub = fmaf(xr[t], qf[t], sub);
                        }
                        acc1[r] = fmaf(d, sub, acc1[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m_u) {
            float sum0 = row32_sum_fast(acc0[r]);
            if (lane == 0u && j0 < n) {
                arena[out_off + r * n + j0] = sum0;
            }
            float sum1 = row32_sum_fast(acc1[r]);
            if (lane == 0u && j1 < n) {
                arena[out_off + r * n + j1] = sum1;
            }
        }
    }
}

// 256-tiled LDS few-row Q6_K GEMV (m <= 8, 2 cols/warp = 16 cols/CTA).
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q6_k_tiled(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;
    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];

    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)warp;
    unsigned long long j1 = j0 + 8ull;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 210ull;
    unsigned long long rb0 = j0 * row_bytes;
    unsigned long long rb1 = j1 * row_bytes;

    unsigned int oi = lane * 8u;
    unsigned int h = oi >> 7u;
    unsigned int quad = (oi >> 5u) & 3u;
    unsigned int l0 = oi & 31u;
    unsigned int sc_off = 192u + h * 8u + (l0 >> 4u) + quad * 2u;
    unsigned int q_off = h * 64u + l0 + (quad & 1u) * 32u;
    unsigned int h_off = 128u + h * 32u + l0;
    unsigned int lo_shift = (quad >> 1u) * 4u;
    unsigned int qh_shift = quad * 2u;

    float acc0[GGUF_GEMV_MAX_ROWS] = {0.0f};
    float acc1[GGUF_GEMV_MAX_ROWS] = {0.0f};
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    unsigned int total_x = m_u * 256u;

    for (unsigned long long k_base = 0ull; k_base < k; k_base += 256ull) {
        if (x4) {
            unsigned int total4 = m_u * 64u;
            for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
                unsigned int r = idx4 >> 6u;
                unsigned int c4 = idx4 & 63u;
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    *reinterpret_cast<const float4*>(arena + x_off + (unsigned long long)r * k + k_base + (unsigned long long)(c4 * 4u));
            }
        } else {
            for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
                unsigned int r = idx >> 8u;
                unsigned int c = idx & 255u;
                x_sh[idx] = arena[x_off + (unsigned long long)r * k + k_base + (unsigned long long)c];
            }
        }
        __syncthreads();

        unsigned long long blk_off = (k_base >> 8ull) * 210ull;
        if (j0 < n) {
            unsigned long long base = rb0 + blk_off;
            float dl = rd_f16_bits(arena, w_word, base + 208ull)
                * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
            unsigned int l0w, l1w, h0w, h1w;
            rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
            rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                qf[t] = (float)q;
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + oi;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc0[r] = fmaf(dl, sub, acc0[r]);
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + oi;
                        float sub = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub = fmaf(xr[t], qf[t], sub);
                        }
                        acc0[r] = fmaf(dl, sub, acc0[r]);
                    }
                }
            }
        }
        if (j1 < n) {
            unsigned long long base = rb1 + blk_off;
            float dl = rd_f16_bits(arena, w_word, base + 208ull)
                * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
            unsigned int l0w, l1w, h0w, h1w;
            rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
            rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                qf[t] = (float)q;
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + oi;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc1[r] = fmaf(dl, sub, acc1[r]);
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + oi;
                        float sub = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub = fmaf(xr[t], qf[t], sub);
                        }
                        acc1[r] = fmaf(dl, sub, acc1[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m_u) {
            float sum0 = row32_sum_fast(acc0[r]);
            if (lane == 0u && j0 < n) {
                arena[out_off + r * n + j0] = sum0;
            }
            float sum1 = row32_sum_fast(acc1[r]);
            if (lane == 0u && j1 < n) {
                arena[out_off + r * n + j1] = sum1;
            }
        }
    }
}

// Fused Q6_K (k=256) HC-up + Qwen4HcMixCollapse (hc=4, m <= 8, 8 d-cols per CTA, 1 warp/d-col).
extern "C" __global__ void dequant_matmul_gguf_hc_collapse_q6_k_k256(
    float* arena,
    unsigned long long m,
    unsigned long long d,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long xn_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;

    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];
    if ((x_off & 3ull) == 0ull) {
        unsigned int total4 = m_u * 64u;
        for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
            reinterpret_cast<float4*>(x_sh)[idx4] =
                reinterpret_cast<const float4*>(arena + x_off)[idx4];
        }
    } else {
        unsigned int total_x = m_u * 256u;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            x_sh[idx] = arena[x_off + idx];
        }
    }
    __syncthreads();

    unsigned long long di = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;
    if (di >= d) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned int oi = lane * 8u;
    unsigned int h = oi >> 7u;
    unsigned int quad = (oi >> 5u) & 3u;
    unsigned int l0 = oi & 31u;
    unsigned int sc_off = 192u + h * 8u + (l0 >> 4u) + quad * 2u;
    unsigned int q_off = h * 64u + l0 + (quad & 1u) * 32u;
    unsigned int h_off = 128u + h * 32u + l0;
    unsigned int lo_shift = (quad >> 1u) * 4u;
    unsigned int qh_shift = quad * 2u;

    if (m_u == 1u) {
        float out_acc = 0.0f;
        const float* xr = x_sh + oi;
        float x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
        float x4 = xr[4], x5 = xr[5], x6 = xr[6], x7 = xr[7];
        #pragma unroll
        for (unsigned int h_idx = 0u; h_idx < 4u; ++h_idx) {
            unsigned long long base = ((unsigned long long)h_idx * d + di) * 210ull;
            float dl = rd_f16_bits(arena, w_word, base + 208ull)
                * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
            unsigned int l0w, l1w, h0w, h1w;
            rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
            rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
            float sub = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                float xv = (t == 0u) ? x0 : (t == 1u) ? x1 : (t == 2u) ? x2 : (t == 3u) ? x3
                    : (t == 4u) ? x4 : (t == 5u) ? x5 : (t == 6u) ? x6 : x7;
                sub = fmaf(xv, (float)q, sub);
            }
            float sum = row32_sum_fast(dl * sub);
            if (lane == 0u) {
                float sig = 1.0f / (1.0f + expf(-sum));
                out_acc += arena[xn_off + (unsigned long long)h_idx * d + di] * sig;
            }
        }
        if (lane == 0u) {
            arena[out_off + di] = out_acc / 4.0f;
        }
        return;
    }

    float out_acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    #pragma unroll
    for (unsigned int h_idx = 0u; h_idx < 4u; ++h_idx) {
        unsigned long long base = ((unsigned long long)h_idx * d + di) * 210ull;
        float dl = rd_f16_bits(arena, w_word, base + 208ull)
            * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
        unsigned int l0w, l1w, h0w, h1w;
        rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
        rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
        float qf[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int sh = (t & 3u) * 8u;
            unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
            unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
            int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
            qf[t] = (float)q;
        }
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m_u) {
                const float* xr = x_sh + r * 256u + oi;
                float sub = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) {
                    sub = fmaf(xr[t], qf[t], sub);
                }
                float sum = row32_sum_fast(dl * sub);
                if (lane == 0u) {
                    float sig = 1.0f / (1.0f + expf(-sum));
                    out_acc[r] += arena[xn_off + ((unsigned long long)r * 4ull + (unsigned long long)h_idx) * d + di] * sig;
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m_u) {
                arena[out_off + (unsigned long long)r * d + di] = out_acc[r] / 4.0f;
            }
        }
    }
}

// Fused Q8_0 (k=256) HC-up + Qwen4HcMixCollapse (hc=4, m <= 8, 8 d-cols per CTA, 1 warp/d-col).
extern "C" __global__ void dequant_matmul_gguf_hc_collapse_q8_0_k256(
    float* arena,
    unsigned long long m,
    unsigned long long d,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long xn_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;

    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];
    if ((x_off & 3ull) == 0ull) {
        unsigned int total4 = m_u * 64u;
        for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
            reinterpret_cast<float4*>(x_sh)[idx4] =
                reinterpret_cast<const float4*>(arena + x_off)[idx4];
        }
    } else {
        unsigned int total_x = m_u * 256u;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            x_sh[idx] = arena[x_off + idx];
        }
    }
    __syncthreads();

    unsigned long long di = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;
    if (di >= d) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 272ull;
    unsigned long long e0 = (unsigned long long)lane * 8ull;
    float out_acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    #pragma unroll
    for (unsigned int h_idx = 0u; h_idx < 4u; ++h_idx) {
        unsigned long long j = (unsigned long long)h_idx * d + di;
        unsigned long long base = j * row_bytes + (unsigned long long)(lane >> 2u) * 34ull;
        float sc = rd_f16_bits(arena, w_word, base);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
        float qf[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            qf[t] = (float)sx8(b);
        }
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m_u) {
                const float* xr = x_sh + r * 256u + lane * 8u;
                float sub = 0.0f;
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; t++) {
                    sub = fmaf(xr[t], qf[t], sub);
                }
                float sum = row32_sum_fast(sc * sub);
                if (lane == 0u) {
                    float sig = 1.0f / (1.0f + expf(-sum));
                    out_acc[r] += arena[xn_off + ((unsigned long long)r * 4ull + (unsigned long long)h_idx) * d + di] * sig;
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
            if (r < m_u) {
                arena[out_off + (unsigned long long)r * d + di] = out_acc[r] / 4.0f;
            }
        }
    }
}

// 256-tiled LDS Q5_K multi-projection GEMV (m <= 8, k % 256 == 0, 8 cols/CTA).
extern "C" __global__ void dequant_matmul_gguf_q5_k_multi_tiled(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long n2,
    unsigned long long x_off,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int m_u = (unsigned int)m;
    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];

    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long total_n = n0 + n1 + n2;
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    unsigned long long out_off = out0_off;
    unsigned long long out_n = n0;
    unsigned long long col = j;
    unsigned long long w_byte_off = w0_byte_off;
    if (j < total_n) {
        if (j < n0) {
            w_byte_off = w0_byte_off;
        } else if (j < n0 + n1) {
            w_byte_off = w1_byte_off;
            out_off = out1_off;
            out_n = n1;
            col = j - n0;
        } else {
            w_byte_off = w2_byte_off;
            out_off = out2_off;
            out_n = n2;
            col = j - n0 - n1;
        }
    }
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 176ull;
    unsigned long long row_base = col * row_bytes;
    unsigned int oi = lane * 8u;
    unsigned int pair = oi >> 6u;
    unsigned int hi = (oi >> 5u) & 1u;
    unsigned int l0 = oi & 31u;
    unsigned int bit = pair * 2u + hi;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
    unsigned int total_x = m_u * 256u;

    for (unsigned long long k_base = 0ull; k_base < k; k_base += 256ull) {
        if (x4) {
            unsigned int total4 = m_u * 64u;
            for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
                unsigned int r = idx4 >> 6u;
                unsigned int c4 = idx4 & 63u;
                reinterpret_cast<float4*>(x_sh)[idx4] =
                    *reinterpret_cast<const float4*>(arena + x_off + (unsigned long long)r * k + k_base + (unsigned long long)(c4 * 4u));
            }
        } else {
            for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
                unsigned int r = idx >> 8u;
                unsigned int c = idx & 255u;
                x_sh[idx] = arena[x_off + (unsigned long long)r * k + k_base + (unsigned long long)c];
            }
        }
        __syncthreads();

        if (j < total_n) {
            unsigned long long base = row_base + (k_base >> 8ull) * 176ull;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, bit, base + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
            unsigned int q0, q1, h0, h1;
            rd8(arena, w_word, base + 48ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
            float nf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int sh = (t & 3u) * 8u;
                unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
                unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
                unsigned int nib = (hi ? (q >> 4u) : (q & 0x0Fu)) + (((qh >> bit) & 1u) << 4u);
                nf[t] = (float)nib;
            }
            if (m_u == GGUF_GEMV_MAX_ROWS) {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    const float* xr = x_sh + r * 256u + oi;
                    float sub_q = 0.0f;
                    float sub_x = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; t++) {
                        sub_q = fmaf(xr[t], nf[t], sub_q);
                        sub_x += xr[t];
                    }
                    acc[r] = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc[r]));
                }
            } else {
                #pragma unroll
                for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                    if (r < m_u) {
                        const float* xr = x_sh + r * 256u + oi;
                        float sub_q = 0.0f;
                        float sub_x = 0.0f;
                        #pragma unroll
                        for (unsigned int t = 0u; t < 8u; t++) {
                            sub_q = fmaf(xr[t], nf[t], sub_q);
                            sub_x += xr[t];
                        }
                        acc[r] = fmaf(dl, sub_q, fmaf(-ml, sub_x, acc[r]));
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m_u) {
            float sum = row32_sum_fast(acc[r]);
            if (lane == 0u && j < total_n) {
                arena[out_off + r * out_n + col] = sum;
            }
        }
    }
}

// Fused routed MoE Q4_K down-projection (s == 1, k == 512, top_k <= 8) + Qwen4MoeCombine.
// Grid: (ceil(n / 16), 1, 1), Block: (256, 1, 1) (8 warps, 2 columns per warp).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_k512_combine(
    float* arena,
    unsigned long long n,
    unsigned long long num_experts,
    unsigned long long top_k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long idx_width,
    unsigned long long idx_row_stride,
    unsigned long long probs_off,
    unsigned long long shared_off,
    unsigned long long sgate_off,
    unsigned long long out_off
) {
    if (top_k == 0ull || top_k > 8ull) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)warp;
    unsigned long long j1 = j0 + 8ull;

    __shared__ float x_sh[4096];
    __shared__ unsigned int s_eid[8];
    __shared__ float s_prob[8];
    __shared__ float s_sgate;

    unsigned int tk = (unsigned int)top_k;
    if (tid < tk) {
        unsigned int idx_pos = u32_strided_idx(tid, (unsigned int)idx_width, (unsigned int)idx_row_stride);
        float ef = arena[idx_off + (unsigned long long)idx_pos];
        s_eid[tid] = (ef >= 0.0f) ? (unsigned int)ef : (unsigned int)num_experts;
        s_prob[tid] = arena[probs_off + (unsigned long long)tid];
    }
    if (tid == 0u) {
        s_sgate = 1.0f / (1.0f + expf(-arena[sgate_off]));
    }

    unsigned int total_x = tk * 512u;
    if ((x_off & 3ull) == 0ull) {
        unsigned int total_x4 = total_x >> 2u;
        const float4* x4_ptr = reinterpret_cast<const float4*>(arena + x_off);
        float4* sh4 = reinterpret_cast<float4*>(x_sh);
        for (unsigned int idx4 = tid; idx4 < total_x4; idx4 += blockDim.x) {
            sh4[idx4] = x4_ptr[idx4];
        }
    } else {
        const float* x_ptr = arena + x_off;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            x_sh[idx] = x_ptr[idx];
        }
    }
    __syncthreads();

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 288ull;
    unsigned int oi = lane * 8u;
    unsigned int pair = oi >> 6u;
    unsigned int hi = (oi >> 5u) & 1u;
    unsigned int l0 = oi & 31u;
    unsigned int sc_idx = pair * 2u + hi;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (unsigned int slot = 0u; slot < tk; ++slot) {
        unsigned long long eid = (unsigned long long)s_eid[slot];
        if (eid >= num_experts) continue;
        float prob = s_prob[slot];
        const float* x_slot = x_sh + (unsigned long long)slot * 512ull;

        float xs0[8], xs1[8];
        load_x8(x_slot, (unsigned long long)lane * 8ull, true, xs0);
        load_x8(x_slot, 256ull + (unsigned long long)lane * 8ull, true, xs1);

        float sum_x0 = 0.0f;
        float sum_x1 = 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            sum_x0 += xs0[t];
            sum_x1 += xs1[t];
        }

        unsigned long long exp_base = eid * (n * row_bytes);
        if (j0 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb0 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb0) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb0 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb0 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            float slot_acc = fmaf(dl, sub_q, -ml * sum_x0);

            unsigned long long b1 = rb0 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            slot_acc = fmaf(dl, sub_q, fmaf(-ml, sum_x1, slot_acc));
            acc0 = fmaf(prob, slot_acc, acc0);
        }
        if (j1 < n) {
            unsigned long long rb1 = exp_base + j1 * row_bytes;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb1 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb1) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb1 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            float slot_acc = fmaf(dl, sub_q, -ml * sum_x0);

            unsigned long long b1 = rb1 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            slot_acc = fmaf(dl, sub_q, fmaf(-ml, sum_x1, slot_acc));
            acc1 = fmaf(prob, slot_acc, acc1);
        }
    }

    float out0 = row32_sum_fast(acc0);
    float out1 = row32_sum_fast(acc1);
    if (lane == 0u) {
        if (j0 < n) {
            arena[out_off + j0] = out0 + arena[shared_off + j0] * s_sgate;
        }
        if (j1 < n) {
            arena[out_off + j1] = out1 + arena[shared_off + j1] * s_sgate;
        }
    }
}

// Fused routed MoE Q4_K down-projection (s == 1, k == 512, top_k <= 8) + shared Q8_0 down-proj + Qwen4MoeCombine.
// Grid: (ceil(n / 16), 1, 1), Block: (256, 1, 1) (8 warps, 2 columns per warp).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_k512_combine_with_shared_q8(
    float* arena,
    unsigned long long n,
    unsigned long long num_experts,
    unsigned long long top_k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long idx_off,
    unsigned long long idx_width,
    unsigned long long idx_row_stride,
    unsigned long long probs_off,
    unsigned long long sh_x_off,
    unsigned long long sh_w_byte_off,
    unsigned long long sgate_off,
    unsigned long long out_off
) {
    if (top_k == 0ull || top_k > 8ull) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)warp;
    unsigned long long j1 = j0 + 8ull;

    __shared__ float x_sh[4096];
    __shared__ float sh_x_lds[512];
    __shared__ unsigned int s_eid[8];
    __shared__ float s_prob[8];
    __shared__ float s_sgate;

    unsigned int tk = (unsigned int)top_k;
    if (tid < tk) {
        unsigned int idx_pos = u32_strided_idx(tid, (unsigned int)idx_width, (unsigned int)idx_row_stride);
        float ef = arena[idx_off + (unsigned long long)idx_pos];
        s_eid[tid] = (ef >= 0.0f) ? (unsigned int)ef : (unsigned int)num_experts;
        s_prob[tid] = arena[probs_off + (unsigned long long)tid];
    }
    if (tid == 0u) {
        s_sgate = 1.0f / (1.0f + expf(-arena[sgate_off]));
    }

    unsigned int total_x = tk * 512u;
    if ((x_off & 3ull) == 0ull) {
        unsigned int total_x4 = total_x >> 2u;
        const float4* x4_ptr = reinterpret_cast<const float4*>(arena + x_off);
        float4* sh4 = reinterpret_cast<float4*>(x_sh);
        for (unsigned int idx4 = tid; idx4 < total_x4; idx4 += blockDim.x) {
            sh4[idx4] = x4_ptr[idx4];
        }
    } else {
        const float* x_ptr = arena + x_off;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            x_sh[idx] = x_ptr[idx];
        }
    }
    if ((sh_x_off & 3ull) == 0ull) {
        if (tid < 128u) {
            reinterpret_cast<float4*>(sh_x_lds)[tid] =
                reinterpret_cast<const float4*>(arena + sh_x_off)[tid];
        }
    } else {
        for (unsigned int idx = tid; idx < 512u; idx += blockDim.x) {
            sh_x_lds[idx] = arena[sh_x_off + idx];
        }
    }
    __syncthreads();

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 288ull;
    unsigned int oi = lane * 8u;
    unsigned int pair = oi >> 6u;
    unsigned int hi = (oi >> 5u) & 1u;
    unsigned int l0 = oi & 31u;
    unsigned int sc_idx = pair * 2u + hi;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (unsigned int slot = 0u; slot < tk; ++slot) {
        unsigned long long eid = (unsigned long long)s_eid[slot];
        if (eid >= num_experts) continue;
        float prob = s_prob[slot];
        const float* x_slot = x_sh + (unsigned long long)slot * 512ull;

        float xs0[8], xs1[8];
        load_x8(x_slot, (unsigned long long)lane * 8ull, true, xs0);
        load_x8(x_slot, 256ull + (unsigned long long)lane * 8ull, true, xs1);

        float sum_x0 = 0.0f;
        float sum_x1 = 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            sum_x0 += xs0[t];
            sum_x1 += xs1[t];
        }

        unsigned long long exp_base = eid * (n * row_bytes);
        if (j0 < n) {
            unsigned long long rb0 = exp_base + j0 * row_bytes;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb0 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb0) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb0 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb0 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            float slot_acc = fmaf(dl, sub_q, -ml * sum_x0);

            unsigned long long b1 = rb0 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            slot_acc = fmaf(dl, sub_q, fmaf(-ml, sum_x1, slot_acc));
            acc0 = fmaf(prob, slot_acc, acc0);
        }
        if (j1 < n) {
            unsigned long long rb1 = exp_base + j1 * row_bytes;
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sc_idx, rb1 + 4ull, sc, mn);
            float dl = rd_f16_bits(arena, w_word, rb1) * (float)sc;
            float ml = rd_f16_bits(arena, w_word, rb1 + 2ull) * (float)mn;
            unsigned int q0, q1;
            rd8(arena, w_word, rb1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            float sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs0[t], (float)nib, sub_q);
            }
            float slot_acc = fmaf(dl, sub_q, -ml * sum_x0);

            unsigned long long b1 = rb1 + 144ull;
            scale_min_k4(arena, w_word, sc_idx, b1 + 4ull, sc, mn);
            dl = rd_f16_bits(arena, w_word, b1) * (float)sc;
            ml = rd_f16_bits(arena, w_word, b1 + 2ull) * (float)mn;
            rd8(arena, w_word, b1 + 16ull + (unsigned long long)(pair * 32u + l0), q0, q1);
            sub_q = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int q = ((t < 4u) ? (q0 >> ((t & 3u) * 8u)) : (q1 >> ((t & 3u) * 8u))) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                sub_q = fmaf(xs1[t], (float)nib, sub_q);
            }
            slot_acc = fmaf(dl, sub_q, fmaf(-ml, sum_x1, slot_acc));
            acc1 = fmaf(prob, slot_acc, acc1);
        }
    }

    float sh_acc0 = 0.0f;
    float sh_acc1 = 0.0f;
    unsigned long long sh_w_word = sh_w_byte_off / 4ull;
    unsigned long long sh_row_bytes = 544ull;
    if (j0 < n) {
        unsigned long long sh_rb0 = j0 * sh_row_bytes;
        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb0, (unsigned long long)lane * 8ull, sh_x_lds, true, sh_acc0);
        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb0, 256ull + (unsigned long long)lane * 8ull, sh_x_lds, true, sh_acc0);
    }
    if (j1 < n) {
        unsigned long long sh_rb1 = j1 * sh_row_bytes;
        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb1, (unsigned long long)lane * 8ull, sh_x_lds, true, sh_acc1);
        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb1, 256ull + (unsigned long long)lane * 8ull, sh_x_lds, true, sh_acc1);
    }

    float out0 = row32_sum_fast(acc0);
    float out1 = row32_sum_fast(acc1);
    float sh0 = row32_sum_fast(sh_acc0);
    float sh1 = row32_sum_fast(sh_acc1);
    if (lane == 0u) {
        if (j0 < n) {
            arena[out_off + j0] = out0 + sh0 * s_sgate;
        }
        if (j1 < n) {
            arena[out_off + j1] = out1 + sh1 * s_sgate;
        }
    }
}

// Deterministic MoE expert deduplication for m <= 128 (s = 2..16, top_k <= 8).
// Writes u32[1 + 128 + 512] = 2564 bytes into arena_u32 + dedup_off:
//   [0]: u_count
//   [1 .. 1 + u_count]: unique expert id (num_experts if invalid sentinel)
//   [129 + u*4 + 0..1]: 64-bit row bitmask (rows 0..63) for unique entry u
//   [129 + u*4 + 2..3]: 64-bit row bitmask (rows 64..127) for unique entry u
// Launch: grid (1, 1, 1), block (128, 1, 1).
extern "C" __global__ void moe_dedup_bucket(
    float* arena,
    unsigned long long m,
    unsigned long long num_experts,
    unsigned long long idx_off,
    unsigned long long idx_width,
    unsigned long long idx_row_stride,
    unsigned long long dedup_off,
    unsigned long long pad_off,
    unsigned long long x_row_div
) {
    unsigned int tid = threadIdx.x;
    unsigned int m_u = (unsigned int)m;
    if (m_u > 128u) return;

    __shared__ unsigned int s_eid[128];
    __shared__ unsigned int s_first[128];
    __shared__ unsigned long long s_mask_lo[128];
    __shared__ unsigned long long s_mask_hi[128];

    if (tid < m_u) {
        bool masked = false;
        if (pad_off != 0ull && x_row_div > 0ull) {
            unsigned int tok = u32_div_fast(tid, (unsigned int)x_row_div);
            masked = (arena[pad_off + (unsigned long long)tok] < 0.5f);
        }
        if (masked) {
            s_eid[tid] = (unsigned int)num_experts;
        } else {
            unsigned int idx_pos = u32_strided_idx(tid, (unsigned int)idx_width, (unsigned int)idx_row_stride);
            float ef = arena[idx_off + (unsigned long long)idx_pos];
            unsigned int raw = (ef >= 0.0f) ? (unsigned int)ef : (unsigned int)num_experts;
            s_eid[tid] = (raw < (unsigned int)num_experts) ? raw : (unsigned int)num_experts;
        }
    }
    __syncthreads();

    if (tid < m_u) {
        unsigned int my_eid = s_eid[tid];
        unsigned long long mask_lo = 0ull;
        unsigned long long mask_hi = 0ull;
        bool is_first = true;
        for (unsigned int p = 0u; p < m_u; ++p) {
            if (s_eid[p] == my_eid) {
                if (p < tid) {
                    is_first = false;
                    break;
                }
                if (p < 64u) {
                    mask_lo |= (1ull << p);
                } else {
                    mask_hi |= (1ull << (p - 64u));
                }
            }
        }
        s_first[tid] = is_first ? 1u : 0u;
        s_mask_lo[tid] = mask_lo;
        s_mask_hi[tid] = mask_hi;
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int* out_u32 = reinterpret_cast<unsigned int*>(arena) + dedup_off;
        unsigned int u_count = 0u;
        for (unsigned int r = 0u; r < m_u; ++r) {
            if (s_first[r] != 0u) {
                out_u32[1u + u_count] = s_eid[r];
                unsigned long long mlo = s_mask_lo[r];
                unsigned long long mhi = s_mask_hi[r];
                out_u32[129u + u_count * 4u + 0u] = (unsigned int)(mlo & 0xFFFFFFFFull);
                out_u32[129u + u_count * 4u + 1u] = (unsigned int)(mlo >> 32u);
                out_u32[129u + u_count * 4u + 2u] = (unsigned int)(mhi & 0xFFFFFFFFull);
                out_u32[129u + u_count * 4u + 3u] = (unsigned int)(mhi >> 32u);
                u_count++;
            }
        }
        out_u32[0] = u_count;
    }
}

#define MOE_DEDUP_POP(M0, M1, M2, M3, R_OUT) \
    do { \
        if ((M0) != 0u) { \
            unsigned int _b = (unsigned int)__ffs((int)(M0)) - 1u; \
            (M0) &= ((M0) - 1u); \
            (R_OUT) = (int)_b; \
        } else if ((M1) != 0u) { \
            unsigned int _b = (unsigned int)__ffs((int)(M1)) - 1u; \
            (M1) &= ((M1) - 1u); \
            (R_OUT) = (int)(32u + _b); \
        } else if ((M2) != 0u) { \
            unsigned int _b = (unsigned int)__ffs((int)(M2)) - 1u; \
            (M2) &= ((M2) - 1u); \
            (R_OUT) = (int)(64u + _b); \
        } else if ((M3) != 0u) { \
            unsigned int _b = (unsigned int)__ffs((int)(M3)) - 1u; \
            (M3) &= ((M3) - 1u); \
            (R_OUT) = (int)(96u + _b); \
        } else { \
            (R_OUT) = -1; \
        } \
    } while (0)

// Decode-once deduplicated routed MoE IQ4_XS gate + up + SwiGLU for m = 9..128.
// Reads each unique expert's gate/up weights ONCE across all tokens selecting it.
// Grid: (ceil(n / 8), m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_dedup(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_gate_byte_off,
    unsigned long long w_up_byte_off,
    unsigned long long dedup_off,
    unsigned long long out_off,
    unsigned long long x_row_div
) {
    unsigned int u_idx = blockIdx.y;
    const unsigned int* dedup = reinterpret_cast<const unsigned int*>(arena) + dedup_off;
    unsigned int u_count = dedup[0];
    if (u_idx >= u_count) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();

    unsigned long long eid = (unsigned long long)dedup[1u + u_idx];
    unsigned int m0 = dedup[129u + u_idx * 4u + 0u];
    unsigned int m1 = dedup[129u + u_idx * 4u + 1u];
    unsigned int m2 = dedup[129u + u_idx * 4u + 2u];
    unsigned int m3 = dedup[129u + u_idx * 4u + 3u];

    if (eid >= num_experts) {
        if (lane == 0u && j < n) {
            #pragma unroll
            for (unsigned int wi = 0u; wi < 4u; ++wi) {
                unsigned int mw = (wi == 0u) ? m0 : (wi == 1u ? m1 : (wi == 2u ? m2 : m3));
                while (mw != 0u) {
                    unsigned int b = (unsigned int)__ffs((int)mw) - 1u;
                    mw &= (mw - 1u);
                    arena[out_off + (unsigned long long)(wi * 32u + b) * n + j] = 0.0f;
                }
            }
        }
        return;
    }

    unsigned long long wg_word = w_gate_byte_off / 4ull;
    unsigned long long wu_word = w_up_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    unsigned long long rb = eid * (n * row_bytes) + j * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;

    while ((m0 | m1 | m2 | m3) != 0u) {
        int rn0, rn1, rn2, rn3;
        MOE_DEDUP_POP(m0, m1, m2, m3, rn0);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn1);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn2);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn3);
        unsigned int cnt = (rn0 >= 0) ? ((rn1 >= 0) ? ((rn2 >= 0) ? ((rn3 >= 0) ? 4u : 3u) : 2u) : 1u) : 0u;
        unsigned int r0 = (rn0 >= 0) ? (unsigned int)rn0 : 0u;
        unsigned int r1 = (rn1 >= 0) ? (unsigned int)rn1 : 0u;
        unsigned int r2 = (rn2 >= 0) ? (unsigned int)rn2 : 0u;
        unsigned int r3 = (rn3 >= 0) ? (unsigned int)rn3 : 0u;
        const float* xp0 = arena + x_off + (unsigned long long)u32_div_fast(r0, (unsigned int)x_row_div) * k;
        const float* xp1 = arena + x_off + (unsigned long long)u32_div_fast(r1, (unsigned int)x_row_div) * k;
        const float* xp2 = arena + x_off + (unsigned long long)u32_div_fast(r2, (unsigned int)x_row_div) * k;
        const float* xp3 = arena + x_off + (unsigned long long)u32_div_fast(r3, (unsigned int)x_row_div) * k;

        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;
        if (j < n) {
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                float dl_g, dl_u;
                float wg_v[8], wu_v[8];
                iq4_xs_unpack8(arena, wg_word, rb, e0, s_iq4nl, dl_g, wg_v);
                iq4_xs_unpack8(arena, wu_word, rb, e0, s_iq4nl, dl_u, wu_v);
                #define IQ4_DEDUP_STEP(XP_, AG_, AU_) \
                    do { \
                        float xs[8]; \
                        load_x8((XP_), e0, x4, xs); \
                        float sub_g = 0.0f, sub_u = 0.0f; \
                        for (unsigned int t = 0u; t < 8u; t++) { \
                            sub_g = fmaf(xs[t], wg_v[t], sub_g); \
                            sub_u = fmaf(xs[t], wu_v[t], sub_u); \
                        } \
                        (AG_) = fmaf(dl_g, sub_g, (AG_)); \
                        (AU_) = fmaf(dl_u, sub_u, (AU_)); \
                    } while (0)
                if (cnt > 0u) { IQ4_DEDUP_STEP(xp0, acc_g0, acc_u0); }
                if (cnt > 1u) { IQ4_DEDUP_STEP(xp1, acc_g1, acc_u1); }
                if (cnt > 2u) { IQ4_DEDUP_STEP(xp2, acc_g2, acc_u2); }
                if (cnt > 3u) { IQ4_DEDUP_STEP(xp3, acc_g3, acc_u3); }
                #undef IQ4_DEDUP_STEP
            }
        }
        #define IQ4_DEDUP_STORE(R_, AG_, AU_) \
            do { \
                float sg = row32_sum_fast((AG_)); \
                float su = row32_sum_fast((AU_)); \
                if (lane == 0u && j < n) { \
                    arena[out_off + (unsigned long long)(R_) * n + j] = (sg / (1.0f + expf(-sg))) * su; \
                } \
            } while (0)
        if (cnt > 0u) { IQ4_DEDUP_STORE(r0, acc_g0, acc_u0); }
        if (cnt > 1u) { IQ4_DEDUP_STORE(r1, acc_g1, acc_u1); }
        if (cnt > 2u) { IQ4_DEDUP_STORE(r2, acc_g2, acc_u2); }
        if (cnt > 3u) { IQ4_DEDUP_STORE(r3, acc_g3, acc_u3); }
        #undef IQ4_DEDUP_STORE
    }
}

// Decode-once deduplicated routed MoE Q4_K down-projection (k == 512, m = 9..128).
// Stages up to 4 rows in 8 KiB LDS (`x_sh[4][512]`) per weight read.
// Grid: (ceil(n / 8), m, 1), Block: (256, 1, 1) (8 warps, 1 column per warp).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_k512_dedup(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long dedup_off,
    unsigned long long out_off,
    unsigned long long x_row_div
) {
    unsigned int u_idx = blockIdx.y;
    const unsigned int* dedup = reinterpret_cast<const unsigned int*>(arena) + dedup_off;
    unsigned int u_count = dedup[0];
    if (u_idx >= u_count) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    unsigned long long eid = (unsigned long long)dedup[1u + u_idx];
    unsigned int m0 = dedup[129u + u_idx * 4u + 0u];
    unsigned int m1 = dedup[129u + u_idx * 4u + 1u];
    unsigned int m2 = dedup[129u + u_idx * 4u + 2u];
    unsigned int m3 = dedup[129u + u_idx * 4u + 3u];

    if (eid >= num_experts) {
        if (lane == 0u && j0 < n) {
            #pragma unroll
            for (unsigned int wi = 0u; wi < 4u; ++wi) {
                unsigned int mw = (wi == 0u) ? m0 : (wi == 1u ? m1 : (wi == 2u ? m2 : m3));
                while (mw != 0u) {
                    unsigned int b = (unsigned int)__ffs((int)mw) - 1u;
                    mw &= (mw - 1u);
                    arena[out_off + (unsigned long long)(wi * 32u + b) * n + j0] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ float x_sh[4u * 512u];
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 288ull;
    unsigned long long exp_base = eid * (n * row_bytes);

    while ((m0 | m1 | m2 | m3) != 0u) {
        int rn0, rn1, rn2, rn3;
        MOE_DEDUP_POP(m0, m1, m2, m3, rn0);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn1);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn2);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn3);
        unsigned int cnt = (rn0 >= 0) ? ((rn1 >= 0) ? ((rn2 >= 0) ? ((rn3 >= 0) ? 4u : 3u) : 2u) : 1u) : 0u;
        unsigned int r0 = (rn0 >= 0) ? (unsigned int)rn0 : 0u;
        unsigned int r1 = (rn1 >= 0) ? (unsigned int)rn1 : 0u;
        unsigned int r2 = (rn2 >= 0) ? (unsigned int)rn2 : 0u;
        unsigned int r3 = (rn3 >= 0) ? (unsigned int)rn3 : 0u;
        #define Q4K_DEDUP_STAGE(CI_, R_) \
            if (cnt > (CI_)) { \
                unsigned int xr = u32_div_fast((R_), (unsigned int)x_row_div); \
                const float* xg = arena + x_off + (unsigned long long)xr * 512ull; \
                float* xd = x_sh + (unsigned long long)(CI_) * 512ull; \
                if ((x_off & 3ull) == 0ull) { \
                    if (tid < 128u) { \
                        reinterpret_cast<float4*>(xd)[tid] = reinterpret_cast<const float4*>(xg)[tid]; \
                    } \
                } else { \
                    for (unsigned int idx = tid; idx < 512u; idx += blockDim.x) { \
                        xd[idx] = xg[idx]; \
                    } \
                } \
            }
        Q4K_DEDUP_STAGE(0u, r0);
        Q4K_DEDUP_STAGE(1u, r1);
        Q4K_DEDUP_STAGE(2u, r2);
        Q4K_DEDUP_STAGE(3u, r3);
        #undef Q4K_DEDUP_STAGE
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (j0 < n) {
            unsigned int pair = lane >> 3u;
            unsigned int sub  = lane & 7u;
            unsigned int l0   = sub * 4u;
            unsigned long long rb_w = w_word + ((exp_base + j0 * row_bytes) >> 2ull);
            #pragma nounroll
            for (unsigned int b = 0u; b < 2u; ++b) {
                unsigned long long blk_w = rb_w + (unsigned long long)b * 36ull;
                unsigned int qs_w  = __float_as_uint(arena[blk_w + 4ull + (unsigned long long)lane]);
                unsigned int hdr_w = (lane < 4u) ? __float_as_uint(arena[blk_w + (unsigned long long)lane]) : 0u;
                unsigned int d_dm  = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 0, 32);
                unsigned int sc_w0 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 1, 32);
                unsigned int sc_w1 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 2, 32);
                unsigned int sc_w2 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 3, 32);

                float d = f16_bits_to_f32(d_dm & 0xFFFFu);
                float dmin = f16_bits_to_f32(d_dm >> 16u);
                unsigned int p_lo = (pair & 1u) * 16u;
                unsigned int s_lo = sc_w0 >> p_lo;
                unsigned int s_mi = sc_w1 >> p_lo;
                unsigned int s_hi = sc_w2 >> p_lo;
                unsigned int sc0, mn0, sc1, mn1;
                if (pair < 2u) {
                    sc0 = s_lo & 63u;
                    mn0 = s_mi & 63u;
                    sc1 = (s_lo >> 8u) & 63u;
                    mn1 = (s_mi >> 8u) & 63u;
                } else {
                    sc0 = (s_hi & 0xFu) | (((s_lo >> 6u) & 3u) << 4u);
                    mn0 = ((s_hi >> 4u) & 0xFu) | (((s_mi >> 6u) & 3u) << 4u);
                    sc1 = ((s_hi >> 8u) & 0xFu) | (((s_lo >> 14u) & 3u) << 4u);
                    mn1 = ((s_hi >> 12u) & 0xFu) | (((s_mi >> 14u) & 3u) << 4u);
                }
                float dl0 = d * (float)sc0;
                float ml0 = dmin * (float)mn0;
                float dl1 = d * (float)sc1;
                float ml1 = dmin * (float)mn1;

                unsigned int xb0 = b * 256u + pair * 64u + l0;
                unsigned int xb1 = xb0 + 32u;
                unsigned int qb0 = qs_w & 0xFFu;
                unsigned int qb1 = (qs_w >> 8u) & 0xFFu;
                unsigned int qb2 = (qs_w >> 16u) & 0xFFu;
                unsigned int qb3 = (qs_w >> 24u) & 0xFFu;
                #define Q4K_DEDUP_DOT(CI_, ACC_) \
                    if (cnt > (CI_)) { \
                        const float* x_ci = x_sh + (unsigned long long)(CI_) * 512ull; \
                        float4 xa = *reinterpret_cast<const float4*>(x_ci + xb0); \
                        float4 xb = *reinterpret_cast<const float4*>(x_ci + xb1); \
                        float sum_xa = (xa.x + xa.y) + (xa.z + xa.w); \
                        float sum_xb = (xb.x + xb.y) + (xb.z + xb.w); \
                        float sub_qa = fmaf(xa.x, (float)(qb0 & 0x0Fu), 0.0f); \
                        sub_qa = fmaf(xa.y, (float)(qb1 & 0x0Fu), sub_qa); \
                        sub_qa = fmaf(xa.z, (float)(qb2 & 0x0Fu), sub_qa); \
                        sub_qa = fmaf(xa.w, (float)(qb3 & 0x0Fu), sub_qa); \
                        float sub_qb = fmaf(xb.x, (float)(qb0 >> 4u), 0.0f); \
                        sub_qb = fmaf(xb.y, (float)(qb1 >> 4u), sub_qb); \
                        sub_qb = fmaf(xb.z, (float)(qb2 >> 4u), sub_qb); \
                        sub_qb = fmaf(xb.w, (float)(qb3 >> 4u), sub_qb); \
                        (ACC_) = fmaf(dl0, sub_qa, fmaf(-ml0, sum_xa, (ACC_))); \
                        (ACC_) = fmaf(dl1, sub_qb, fmaf(-ml1, sum_xb, (ACC_))); \
                    }
                Q4K_DEDUP_DOT(0u, acc0);
                Q4K_DEDUP_DOT(1u, acc1);
                Q4K_DEDUP_DOT(2u, acc2);
                Q4K_DEDUP_DOT(3u, acc3);
                #undef Q4K_DEDUP_DOT
            }
        }

        #define Q4K_DEDUP_STORE(CI_, R_, ACC_) \
            if (cnt > (CI_)) { \
                float out_v = row32_sum_fast((ACC_)); \
                if (lane == 0u && j0 < n) { \
                    arena[out_off + (unsigned long long)(R_) * n + j0] = out_v; \
                } \
            }
        Q4K_DEDUP_STORE(0u, r0, acc0);
        Q4K_DEDUP_STORE(1u, r1, acc1);
        Q4K_DEDUP_STORE(2u, r2, acc2);
        Q4K_DEDUP_STORE(3u, r3, acc3);
        #undef Q4K_DEDUP_STORE
        __syncthreads();
    }
}

// Fused deduplicated routed IQ4_XS SwiGLU + shared-expert Q8_0 gate+up+SwiGLU (`blockIdx.y == m`), m = 9..64.
// Grid: (ceil(max(n, sh_n) / 8), m + 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_dedup(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_gate_byte_off,
    unsigned long long w_up_byte_off,
    unsigned long long dedup_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long sh_n,
    unsigned long long sh_wg_byte_off,
    unsigned long long sh_wu_byte_off,
    unsigned long long sh_out_off
) {
    unsigned int u_idx = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    if ((unsigned long long)u_idx == m) {
        if (j >= sh_n) return;
        unsigned int s_sh = (unsigned int)(m / ((x_row_div > 0ull) ? x_row_div : 1ull));
        if (s_sh == 0u) s_sh = 1u;
        unsigned long long swg_word = sh_wg_byte_off / 4ull;
        unsigned long long swu_word = sh_wu_byte_off / 4ull;
        unsigned long long sh_row_bytes = (k >> 5ull) * 34ull;
        unsigned long long sh_rb = j * sh_row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned int tok_base = 0u; tok_base < s_sh; tok_base += 4u) {
            unsigned int cnt = s_sh - tok_base;
            if (cnt > 4u) cnt = 4u;
            const float* xp0 = arena + x_off + (unsigned long long)(tok_base + 0u) * k;
            const float* xp1 = arena + x_off + (unsigned long long)(tok_base + 1u) * k;
            const float* xp2 = arena + x_off + (unsigned long long)(tok_base + 2u) * k;
            const float* xp3 = arena + x_off + (unsigned long long)(tok_base + 3u) * k;
            float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
            float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;
            for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
                float dl_g, dl_u;
                float wg_v[8], wu_v[8];
                q8_0_unpack8_ride(arena, swg_word, sh_rb, e0, dl_g, wg_v);
                q8_0_unpack8_ride(arena, swu_word, sh_rb, e0, dl_u, wu_v);
                #define SH_IQ4_STEP(XP_, AG_, AU_) \
                    do { \
                        float xs[8]; \
                        load_x8((XP_), e0, x4, xs); \
                        float sub_g = 0.0f, sub_u = 0.0f; \
                        for (unsigned int t = 0u; t < 8u; t++) { \
                            sub_g = fmaf(xs[t], wg_v[t], sub_g); \
                            sub_u = fmaf(xs[t], wu_v[t], sub_u); \
                        } \
                        (AG_) = fmaf(dl_g, sub_g, (AG_)); \
                        (AU_) = fmaf(dl_u, sub_u, (AU_)); \
                    } while (0)
                if (cnt > 0u) { SH_IQ4_STEP(xp0, acc_g0, acc_u0); }
                if (cnt > 1u) { SH_IQ4_STEP(xp1, acc_g1, acc_u1); }
                if (cnt > 2u) { SH_IQ4_STEP(xp2, acc_g2, acc_u2); }
                if (cnt > 3u) { SH_IQ4_STEP(xp3, acc_g3, acc_u3); }
                #undef SH_IQ4_STEP
            }
            #define SH_IQ4_STORE(CI_, AG_, AU_) \
                if (cnt > (CI_)) { \
                    float sg = row32_sum_fast((AG_)); \
                    float su = row32_sum_fast((AU_)); \
                    if (lane == 0u) { \
                        arena[sh_out_off + (unsigned long long)(tok_base + (CI_)) * sh_n + j] = (sg / (1.0f + expf(-sg))) * su; \
                    } \
                }
            SH_IQ4_STORE(0u, acc_g0, acc_u0);
            SH_IQ4_STORE(1u, acc_g1, acc_u1);
            SH_IQ4_STORE(2u, acc_g2, acc_u2);
            SH_IQ4_STORE(3u, acc_g3, acc_u3);
            #undef SH_IQ4_STORE
        }
        return;
    }

    const unsigned int* dedup = reinterpret_cast<const unsigned int*>(arena) + dedup_off;
    unsigned int u_count = dedup[0];
    if (u_idx >= u_count || j >= n) return;

    __shared__ float s_iq4nl[16];
    if (tid < 16u) {
        s_iq4nl[tid] = (float)kvalues_iq4nl_d[tid];
    }
    __syncthreads();

    unsigned long long eid = (unsigned long long)dedup[1u + u_idx];
    unsigned int m0 = dedup[129u + u_idx * 4u + 0u];
    unsigned int m1 = dedup[129u + u_idx * 4u + 1u];
    unsigned int m2 = dedup[129u + u_idx * 4u + 2u];
    unsigned int m3 = dedup[129u + u_idx * 4u + 3u];

    if (eid >= num_experts) {
        if (lane == 0u) {
            #pragma unroll
            for (unsigned int wi = 0u; wi < 4u; ++wi) {
                unsigned int mw = (wi == 0u) ? m0 : (wi == 1u ? m1 : (wi == 2u ? m2 : m3));
                while (mw != 0u) {
                    unsigned int b = (unsigned int)__ffs((int)mw) - 1u;
                    mw &= (mw - 1u);
                    arena[out_off + (unsigned long long)(wi * 32u + b) * n + j] = 0.0f;
                }
            }
        }
        return;
    }

    unsigned long long wg_word = w_gate_byte_off / 4ull;
    unsigned long long wu_word = w_up_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 136ull;
    unsigned long long rb = eid * (n * row_bytes) + j * row_bytes;
    bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;

    while ((m0 | m1 | m2 | m3) != 0u) {
        int rn0, rn1, rn2, rn3;
        MOE_DEDUP_POP(m0, m1, m2, m3, rn0);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn1);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn2);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn3);
        unsigned int cnt = (rn0 >= 0) ? ((rn1 >= 0) ? ((rn2 >= 0) ? ((rn3 >= 0) ? 4u : 3u) : 2u) : 1u) : 0u;
        unsigned int r0 = (rn0 >= 0) ? (unsigned int)rn0 : 0u;
        unsigned int r1 = (rn1 >= 0) ? (unsigned int)rn1 : 0u;
        unsigned int r2 = (rn2 >= 0) ? (unsigned int)rn2 : 0u;
        unsigned int r3 = (rn3 >= 0) ? (unsigned int)rn3 : 0u;
        const float* xp0 = arena + x_off + (unsigned long long)u32_div_fast(r0, (unsigned int)x_row_div) * k;
        const float* xp1 = arena + x_off + (unsigned long long)u32_div_fast(r1, (unsigned int)x_row_div) * k;
        const float* xp2 = arena + x_off + (unsigned long long)u32_div_fast(r2, (unsigned int)x_row_div) * k;
        const float* xp3 = arena + x_off + (unsigned long long)u32_div_fast(r3, (unsigned int)x_row_div) * k;

        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float dl_g, dl_u;
            float wg_v[8], wu_v[8];
            iq4_xs_unpack8(arena, wg_word, rb, e0, s_iq4nl, dl_g, wg_v);
            iq4_xs_unpack8(arena, wu_word, rb, e0, s_iq4nl, dl_u, wu_v);
            #define IQ4R_DEDUP_STEP(XP_, AG_, AU_) \
                do { \
                    float xs[8]; \
                    load_x8((XP_), e0, x4, xs); \
                    float sub_g = 0.0f, sub_u = 0.0f; \
                    for (unsigned int t = 0u; t < 8u; t++) { \
                        sub_g = fmaf(xs[t], wg_v[t], sub_g); \
                        sub_u = fmaf(xs[t], wu_v[t], sub_u); \
                    } \
                    (AG_) = fmaf(dl_g, sub_g, (AG_)); \
                    (AU_) = fmaf(dl_u, sub_u, (AU_)); \
                } while (0)
            if (cnt > 0u) { IQ4R_DEDUP_STEP(xp0, acc_g0, acc_u0); }
            if (cnt > 1u) { IQ4R_DEDUP_STEP(xp1, acc_g1, acc_u1); }
            if (cnt > 2u) { IQ4R_DEDUP_STEP(xp2, acc_g2, acc_u2); }
            if (cnt > 3u) { IQ4R_DEDUP_STEP(xp3, acc_g3, acc_u3); }
            #undef IQ4R_DEDUP_STEP
        }
        #define IQ4R_DEDUP_STORE(R_, AG_, AU_) \
            do { \
                float sg = row32_sum_fast((AG_)); \
                float su = row32_sum_fast((AU_)); \
                if (lane == 0u) { \
                    arena[out_off + (unsigned long long)(R_) * n + j] = (sg / (1.0f + expf(-sg))) * su; \
                } \
            } while (0)
        if (cnt > 0u) { IQ4R_DEDUP_STORE(r0, acc_g0, acc_u0); }
        if (cnt > 1u) { IQ4R_DEDUP_STORE(r1, acc_g1, acc_u1); }
        if (cnt > 2u) { IQ4R_DEDUP_STORE(r2, acc_g2, acc_u2); }
        if (cnt > 3u) { IQ4R_DEDUP_STORE(r3, acc_g3, acc_u3); }
        #undef IQ4R_DEDUP_STORE
    }
}

// Fused deduplicated routed Q4_K down-projection (k == 512, m = 9..64) + shared Q8_0 down-proj (`blockIdx.y == m`).
// Grid: (ceil(max(n, sh_n) / 8), m + 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_grouped_matmul_gguf_routed_q4_k_k512_ride_q8_dedup(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long num_experts,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long dedup_off,
    unsigned long long out_off,
    unsigned long long x_row_div,
    unsigned long long sh_n,
    unsigned long long sh_x_off,
    unsigned long long sh_w_byte_off,
    unsigned long long sh_out_off,
    unsigned long long sh_m
) {
    unsigned int u_idx = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;

    __shared__ float x_sh[4u * 512u];

    if ((unsigned long long)u_idx == m) {
        if ((unsigned long long)blockIdx.x * 8ull >= sh_n) return;
        unsigned int s_sh = (sh_m > 0ull) ? (unsigned int)sh_m : (unsigned int)(m / ((x_row_div > 0ull) ? x_row_div : 1ull));
        if (s_sh == 0u) s_sh = 1u;
        unsigned long long sh_w_word = sh_w_byte_off / 4ull;
        unsigned long long sh_row_bytes = 544ull;
        bool sh_x4 = (sh_x_off & 3ull) == 0ull;
        for (unsigned int tok_base = 0u; tok_base < s_sh; tok_base += 4u) {
            unsigned int cnt = s_sh - tok_base;
            if (cnt > 4u) cnt = 4u;
            for (unsigned int ci = 0u; ci < cnt; ++ci) {
                const float* xg = arena + sh_x_off + (unsigned long long)(tok_base + ci) * 512ull;
                float* xd = x_sh + (unsigned long long)ci * 512ull;
                if (sh_x4) {
                    if (tid < 128u) {
                        reinterpret_cast<float4*>(xd)[tid] = reinterpret_cast<const float4*>(xg)[tid];
                    }
                } else {
                    for (unsigned int idx = tid; idx < 512u; idx += blockDim.x) {
                        xd[idx] = xg[idx];
                    }
                }
            }
            __syncthreads();

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (j0 < sh_n) {
                unsigned long long sh_rb = j0 * sh_row_bytes;
                #define SH_Q4K_DOT(CI_, ACC_) \
                    if (cnt > (CI_)) { \
                        const float* x_ci = x_sh + (unsigned long long)(CI_) * 512ull; \
                        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb, (unsigned long long)lane * 8ull, x_ci, true, (ACC_)); \
                        gguf_dot8_fast_q8_0(arena, sh_w_word, sh_rb, 256ull + (unsigned long long)lane * 8ull, x_ci, true, (ACC_)); \
                    }
                SH_Q4K_DOT(0u, acc0);
                SH_Q4K_DOT(1u, acc1);
                SH_Q4K_DOT(2u, acc2);
                SH_Q4K_DOT(3u, acc3);
                #undef SH_Q4K_DOT
            }
            #define SH_Q4K_STORE(CI_, ACC_) \
                if (cnt > (CI_)) { \
                    float out_v = row32_sum_fast((ACC_)); \
                    if (lane == 0u && j0 < sh_n) { \
                        arena[sh_out_off + (unsigned long long)(tok_base + (CI_)) * sh_n + j0] = out_v; \
                    } \
                }
            SH_Q4K_STORE(0u, acc0);
            SH_Q4K_STORE(1u, acc1);
            SH_Q4K_STORE(2u, acc2);
            SH_Q4K_STORE(3u, acc3);
            #undef SH_Q4K_STORE
            __syncthreads();
        }
        return;
    }

    const unsigned int* dedup = reinterpret_cast<const unsigned int*>(arena) + dedup_off;
    unsigned int u_count = dedup[0];
    if (u_idx >= u_count) return;

    unsigned long long eid = (unsigned long long)dedup[1u + u_idx];
    unsigned int m0 = dedup[129u + u_idx * 4u + 0u];
    unsigned int m1 = dedup[129u + u_idx * 4u + 1u];
    unsigned int m2 = dedup[129u + u_idx * 4u + 2u];
    unsigned int m3 = dedup[129u + u_idx * 4u + 3u];

    if (eid >= num_experts) {
        if (lane == 0u && j0 < n) {
            #pragma unroll
            for (unsigned int wi = 0u; wi < 4u; ++wi) {
                unsigned int mw = (wi == 0u) ? m0 : (wi == 1u ? m1 : (wi == 2u ? m2 : m3));
                while (mw != 0u) {
                    unsigned int b = (unsigned int)__ffs((int)mw) - 1u;
                    mw &= (mw - 1u);
                    arena[out_off + (unsigned long long)(wi * 32u + b) * n + j0] = 0.0f;
                }
            }
        }
        return;
    }

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = 288ull;
    unsigned long long exp_base = eid * (n * row_bytes);

    while ((m0 | m1 | m2 | m3) != 0u) {
        int rn0, rn1, rn2, rn3;
        MOE_DEDUP_POP(m0, m1, m2, m3, rn0);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn1);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn2);
        MOE_DEDUP_POP(m0, m1, m2, m3, rn3);
        unsigned int cnt = (rn0 >= 0) ? ((rn1 >= 0) ? ((rn2 >= 0) ? ((rn3 >= 0) ? 4u : 3u) : 2u) : 1u) : 0u;
        unsigned int r0 = (rn0 >= 0) ? (unsigned int)rn0 : 0u;
        unsigned int r1 = (rn1 >= 0) ? (unsigned int)rn1 : 0u;
        unsigned int r2 = (rn2 >= 0) ? (unsigned int)rn2 : 0u;
        unsigned int r3 = (rn3 >= 0) ? (unsigned int)rn3 : 0u;
        #define Q4KR_DEDUP_STAGE(CI_, R_) \
            if (cnt > (CI_)) { \
                unsigned int xr = u32_div_fast((R_), (unsigned int)x_row_div); \
                const float* xg = arena + x_off + (unsigned long long)xr * 512ull; \
                float* xd = x_sh + (unsigned long long)(CI_) * 512ull; \
                if ((x_off & 3ull) == 0ull) { \
                    if (tid < 128u) { \
                        reinterpret_cast<float4*>(xd)[tid] = reinterpret_cast<const float4*>(xg)[tid]; \
                    } \
                } else { \
                    for (unsigned int idx = tid; idx < 512u; idx += blockDim.x) { \
                        xd[idx] = xg[idx]; \
                    } \
                } \
            }
        Q4KR_DEDUP_STAGE(0u, r0);
        Q4KR_DEDUP_STAGE(1u, r1);
        Q4KR_DEDUP_STAGE(2u, r2);
        Q4KR_DEDUP_STAGE(3u, r3);
        #undef Q4KR_DEDUP_STAGE
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (j0 < n) {
            unsigned int pair = lane >> 3u;
            unsigned int sub  = lane & 7u;
            unsigned int l0   = sub * 4u;
            unsigned long long rb_w = w_word + ((exp_base + j0 * row_bytes) >> 2ull);
            #pragma nounroll
            for (unsigned int b = 0u; b < 2u; ++b) {
                unsigned long long blk_w = rb_w + (unsigned long long)b * 36ull;
                unsigned int qs_w  = __float_as_uint(arena[blk_w + 4ull + (unsigned long long)lane]);
                unsigned int hdr_w = (lane < 4u) ? __float_as_uint(arena[blk_w + (unsigned long long)lane]) : 0u;
                unsigned int d_dm  = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 0, 32);
                unsigned int sc_w0 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 1, 32);
                unsigned int sc_w1 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 2, 32);
                unsigned int sc_w2 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 3, 32);

                float d = f16_bits_to_f32(d_dm & 0xFFFFu);
                float dmin = f16_bits_to_f32(d_dm >> 16u);
                unsigned int p_lo = (pair & 1u) * 16u;
                unsigned int s_lo = sc_w0 >> p_lo;
                unsigned int s_mi = sc_w1 >> p_lo;
                unsigned int s_hi = sc_w2 >> p_lo;
                unsigned int sc0, mn0, sc1, mn1;
                if (pair < 2u) {
                    sc0 = s_lo & 63u;
                    mn0 = s_mi & 63u;
                    sc1 = (s_lo >> 8u) & 63u;
                    mn1 = (s_mi >> 8u) & 63u;
                } else {
                    sc0 = (s_hi & 0xFu) | (((s_lo >> 6u) & 3u) << 4u);
                    mn0 = ((s_hi >> 4u) & 0xFu) | (((s_mi >> 6u) & 3u) << 4u);
                    sc1 = ((s_hi >> 8u) & 0xFu) | (((s_lo >> 14u) & 3u) << 4u);
                    mn1 = ((s_hi >> 12u) & 0xFu) | (((s_mi >> 14u) & 3u) << 4u);
                }
                float dl0 = d * (float)sc0;
                float ml0 = dmin * (float)mn0;
                float dl1 = d * (float)sc1;
                float ml1 = dmin * (float)mn1;

                unsigned int xb0 = b * 256u + pair * 64u + l0;
                unsigned int xb1 = xb0 + 32u;
                unsigned int qb0 = qs_w & 0xFFu;
                unsigned int qb1 = (qs_w >> 8u) & 0xFFu;
                unsigned int qb2 = (qs_w >> 16u) & 0xFFu;
                unsigned int qb3 = (qs_w >> 24u) & 0xFFu;
                #define Q4KR_DEDUP_DOT(CI_, ACC_) \
                    if (cnt > (CI_)) { \
                        const float* x_ci = x_sh + (unsigned long long)(CI_) * 512ull; \
                        float4 xa = *reinterpret_cast<const float4*>(x_ci + xb0); \
                        float4 xb = *reinterpret_cast<const float4*>(x_ci + xb1); \
                        float sum_xa = (xa.x + xa.y) + (xa.z + xa.w); \
                        float sum_xb = (xb.x + xb.y) + (xb.z + xb.w); \
                        float sub_qa = fmaf(xa.x, (float)(qb0 & 0x0Fu), 0.0f); \
                        sub_qa = fmaf(xa.y, (float)(qb1 & 0x0Fu), sub_qa); \
                        sub_qa = fmaf(xa.z, (float)(qb2 & 0x0Fu), sub_qa); \
                        sub_qa = fmaf(xa.w, (float)(qb3 & 0x0Fu), sub_qa); \
                        float sub_qb = fmaf(xb.x, (float)(qb0 >> 4u), 0.0f); \
                        sub_qb = fmaf(xb.y, (float)(qb1 >> 4u), sub_qb); \
                        sub_qb = fmaf(xb.z, (float)(qb2 >> 4u), sub_qb); \
                        sub_qb = fmaf(xb.w, (float)(qb3 >> 4u), sub_qb); \
                        (ACC_) = fmaf(dl0, sub_qa, fmaf(-ml0, sum_xa, (ACC_))); \
                        (ACC_) = fmaf(dl1, sub_qb, fmaf(-ml1, sum_xb, (ACC_))); \
                    }
                Q4KR_DEDUP_DOT(0u, acc0);
                Q4KR_DEDUP_DOT(1u, acc1);
                Q4KR_DEDUP_DOT(2u, acc2);
                Q4KR_DEDUP_DOT(3u, acc3);
                #undef Q4KR_DEDUP_DOT
            }
        }

        #define Q4KR_DEDUP_STORE(CI_, R_, ACC_) \
            if (cnt > (CI_)) { \
                float out_v = row32_sum_fast((ACC_)); \
                if (lane == 0u && j0 < n) { \
                    arena[out_off + (unsigned long long)(R_) * n + j0] = out_v; \
                } \
            }
        Q4KR_DEDUP_STORE(0u, r0, acc0);
        Q4KR_DEDUP_STORE(1u, r1, acc1);
        Q4KR_DEDUP_STORE(2u, r2, acc2);
        Q4KR_DEDUP_STORE(3u, r3, acc3);
        #undef Q4KR_DEDUP_STORE
        __syncthreads();
    }
}

// RDNA4 (gfx1201) WMMA Q6_K GEMM for speculative verify / draft lm_head (m = 3..8, k % 256 == 0).
// Grid: (ceil(n / 128), 1, 1), Block: (256, 1, 1) (8 warps, 16 columns per warp).
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_q6_k_wmma_gfx12(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;
    if (m_u == 0u || m_u > GGUF_GEMV_MAX_ROWS) return;

    __shared__ __attribute__((aligned(16))) _Float16 x_sh[GGUF_GEMV_MAX_ROWS][256];

    unsigned long long col = (unsigned long long)blockIdx.x * 128ull
        + (unsigned long long)warp * 16ull
        + (unsigned long long)(lane & 15u);
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 256ull) * 210ull;

    unsigned int a_row = lane & 15u;
    unsigned int kh = (lane >> 4u) * 8u;

    rlx_float8 c_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int total_x = m_u * 256u;

    for (unsigned long long k_base = 0ull; k_base < k; k_base += 256ull) {
        for (unsigned int idx = tid; idx < total_x; idx += 256u) {
            unsigned int r = idx >> 8u;
            unsigned int c = idx & 255u;
            x_sh[r][c] = (_Float16)arena[x_off + (unsigned long long)r * k + k_base + (unsigned long long)c];
        }
        __syncthreads();

        unsigned long long base = (col < n) ? (col * row_bytes + (k_base >> 8ull) * 210ull) : 0ull;
        float w_d = (col < n) ? rd_f16_bits(arena, w_word, base + 208ull) : 0.0f;

        for (unsigned int tile16 = 0u; tile16 < 16u; ++tile16) {
            unsigned int oi = tile16 * 16u + kh;
            rlx_half8 a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
            if (a_row < m_u) {
                a_frag = *reinterpret_cast<const rlx_half8*>(&x_sh[a_row][oi]);
            }

            rlx_half8 b_frag = {0, 0, 0, 0, 0, 0, 0, 0};
            if (col < n) {
                unsigned int h = oi >> 7u;
                unsigned int quad = (oi >> 5u) & 3u;
                unsigned int l0 = oi & 31u;
                unsigned int sc_off = 192u + h * 8u + (l0 >> 4u) + quad * 2u;
                unsigned int q_off = h * 64u + l0 + (quad & 1u) * 32u;
                unsigned int h_off = 128u + h * 32u + l0;
                unsigned int lo_shift = (quad >> 1u) * 4u;
                unsigned int qh_shift = quad * 2u;
                float dl = w_d * (float)sx8(rd_byte(arena, w_word, base + (unsigned long long)sc_off));
                unsigned int l0w, l1w, h0w, h1w;
                rd8(arena, w_word, base + (unsigned long long)q_off, l0w, l1w);
                rd8(arena, w_word, base + (unsigned long long)h_off, h0w, h1w);
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; ++t) {
                    unsigned int sh = (t & 3u) * 8u;
                    unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
                    unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
                    int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                    b_frag[t] = (_Float16)(dl * (float)q);
                }
            }

            c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    if (lane < 16u && col < n) {
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
            if (r < m_u) {
                arena[out_off + (unsigned long long)r * n + col] = c_frag[r];
            }
        }
    }
#endif
}

__device__ __forceinline__ float gguf_block256_sum(float v, float* smem, unsigned int tid) {
    v = row32_sum_fast(v);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = v;
    __syncthreads();
    if (tid == 0u) {
        smem[0] = smem[0] + smem[1] + smem[2] + smem[3]
                + smem[4] + smem[5] + smem[6] + smem[7];
    }
    __syncthreads();
    return smem[0];
}

// Fused HC combine + grouped RMSNorm + Q8_0 multi-projection (m == 1, hc == 4, d == 2048).
// Parallelizes combine + RMSNorm across all 4 streams (2 warps/stream, 32 KiB LDS `xn_sh`),
// distributes combine_out/norm_out writes across CTAs 0..3, and computes out0[n0] + out1[n1]
// in Q8_0 across 4 columns/CTA (2 warps/column) with bank-conflict-free float4 LDS loads.
// Grid: (ceil((n0 + n1) / 4), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_hc_combine_rms_norm_mix_q8_0(
    float* arena,
    unsigned long long res_off,
    unsigned long long y_off,
    unsigned long long inject_off,
    unsigned long long gamma_off,
    unsigned long long combine_out_off,
    unsigned long long norm_out_off,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    float inv_hc,
    float eps,
    float silu_scale0
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int h = warp >> 1u;
    unsigned int sub_w = warp & 1u;
    unsigned int st = (sub_w << 5u) | lane;
    __shared__ float xn_sh[8192];

    float n_inv = 1.0f / 2048.0f;
    bool vec4 = (((res_off | y_off | gamma_off | combine_out_off | norm_out_off) & 3ull) == 0ull);
    bool write_out = ((h % gridDim.x) == blockIdx.x);
    unsigned int row_base = h * 2048u;
    float w_inj = 2.0f * (1.0f / (1.0f + expf(-(arena[inject_off + h] * inv_hc))));

    float xr[32];
    float local_sum = 0.0f;
    if (vec4) {
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int idx = st * 4u + k * 256u;
            float4 r = *reinterpret_cast<const float4*>(arena + res_off + row_base + idx);
            float4 y = *reinterpret_cast<const float4*>(arena + y_off + idx);
            float c0 = r.x + y.x * w_inj;
            float c1 = r.y + y.y * w_inj;
            float c2 = r.z + y.z * w_inj;
            float c3 = r.w + y.w * w_inj;
            xr[k * 4u + 0u] = c0;
            xr[k * 4u + 1u] = c1;
            xr[k * 4u + 2u] = c2;
            xr[k * 4u + 3u] = c3;
            local_sum += c0 + c1 + c2 + c3;
            if (write_out) {
                *reinterpret_cast<float4*>(arena + combine_out_off + row_base + idx) =
                    make_float4(c0, c1, c2, c3);
            }
        }
    } else {
        #pragma unroll
        for (unsigned int k = 0u; k < 32u; ++k) {
            unsigned int idx = st + k * 64u;
            float c = arena[res_off + row_base + idx] + arena[y_off + idx] * w_inj;
            xr[k] = c;
            local_sum += c;
            if (write_out) {
                arena[combine_out_off + row_base + idx] = c;
            }
        }
    }

    local_sum = row32_sum_fast(local_sum);
    if (lane == 0u) {
        xn_sh[h * 2u + sub_w] = local_sum;
    }
    __syncthreads();
    float mean = (xn_sh[h * 2u] + xn_sh[h * 2u + 1u]) * n_inv;

    float local_sq = 0.0f;
    #pragma unroll
    for (unsigned int k = 0u; k < 32u; ++k) {
        float diff = xr[k] - mean;
        local_sq += diff * diff;
    }
    local_sq = row32_sum_fast(local_sq);
    if (lane == 0u) {
        xn_sh[8u + h * 2u + sub_w] = local_sq;
    }
    __syncthreads();
    float dev = xn_sh[8u + h * 2u] + xn_sh[8u + h * 2u + 1u];
    float inv_rms = 1.0f / sqrtf(dev * n_inv + mean * mean + eps);
    __syncthreads();

    if (vec4) {
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            unsigned int idx = st * 4u + k * 256u;
            float4 g = *reinterpret_cast<const float4*>(arena + gamma_off + row_base + idx);
            float4 o = make_float4(
                xr[k * 4u + 0u] * inv_rms * g.x,
                xr[k * 4u + 1u] * inv_rms * g.y,
                xr[k * 4u + 2u] * inv_rms * g.z,
                xr[k * 4u + 3u] * inv_rms * g.w
            );
            *reinterpret_cast<float4*>(xn_sh + row_base + idx) = o;
            if (write_out) {
                *reinterpret_cast<float4*>(arena + norm_out_off + row_base + idx) = o;
            }
        }
    } else {
        #pragma unroll
        for (unsigned int k = 0u; k < 32u; ++k) {
            unsigned int idx = st + k * 64u;
            float xn = xr[k] * inv_rms * arena[gamma_off + row_base + idx];
            xn_sh[row_base + idx] = xn;
            if (write_out) {
                arena[norm_out_off + row_base + idx] = xn;
            }
        }
    }
    __syncthreads();

    unsigned int col_group = tid >> 6u;
    unsigned int sub_tid = tid & 63u;
    unsigned long long j = (unsigned long long)blockIdx.x * 4ull + (unsigned long long)col_group;
    unsigned long long total_n = n0 + n1;
    float acc = 0.0f;
    unsigned long long out_off = out0_off;
    unsigned long long col = j;

    if (j < total_n) {
        unsigned long long w_byte_off = w0_byte_off;
        if (j >= n0) {
            w_byte_off = w1_byte_off;
            out_off = out1_off;
            col = j - n0;
        }
        unsigned long long w_word = w_byte_off / 4ull;
        // k = 8192 -> 256 Q8_0 blocks per column -> 256 * 34 = 8704 bytes/col.
        unsigned long long w_row_base = col * 8704ull;
        #pragma nounroll
        for (unsigned int step = 0u; step < 16u; ++step) {
            unsigned int e0 = step * 512u + sub_tid * 8u;
            unsigned int blk = e0 >> 5u;
            unsigned long long base = w_row_base + (unsigned long long)blk * 34ull;
            float d_scale = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (unsigned long long)(e0 & 31u), q0, q1);
            float4 xv0 = *reinterpret_cast<const float4*>(xn_sh + e0);
            float4 xv1 = *reinterpret_cast<const float4*>(xn_sh + e0 + 4u);
            float blk_sum = fmaf(xv0.x, (float)sx8(q0 & 0xFFu), 0.0f);
            blk_sum = fmaf(xv0.y, (float)sx8((q0 >> 8u) & 0xFFu), blk_sum);
            blk_sum = fmaf(xv0.z, (float)sx8((q0 >> 16u) & 0xFFu), blk_sum);
            blk_sum = fmaf(xv0.w, (float)sx8((q0 >> 24u) & 0xFFu), blk_sum);
            blk_sum = fmaf(xv1.x, (float)sx8(q1 & 0xFFu), blk_sum);
            blk_sum = fmaf(xv1.y, (float)sx8((q1 >> 8u) & 0xFFu), blk_sum);
            blk_sum = fmaf(xv1.z, (float)sx8((q1 >> 16u) & 0xFFu), blk_sum);
            blk_sum = fmaf(xv1.w, (float)sx8((q1 >> 24u) & 0xFFu), blk_sum);
            acc = fmaf(d_scale, blk_sum, acc);
        }
    }

    acc = row32_sum_fast(acc);
    __syncthreads();
    if ((sub_tid & 31u) == 0u) {
        xn_sh[col_group * 2u + (sub_tid >> 5u)] = acc;
    }
    __syncthreads();

    if (sub_tid == 0u && j < total_n) {
        float total = xn_sh[col_group * 2u] + xn_sh[col_group * 2u + 1u];
        if (j < n0 && silu_scale0 != 0.0f) {
            float v = total * silu_scale0;
            total = v / (1.0f + expf(-v));
        }
        arena[out_off + col] = total;
    }
}

__device__ __forceinline__ float row32_bcast_sum(float acc) {
    #pragma unroll
    for (unsigned int mask = 16u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor_sync(RLX_SHFL_ALL_LANES, acc, mask, 32);
    }
    return acc;
}

// Fused GDN gated RMSNorm + Q8_0 output projection (`m <= 8`, `head_dim == 128`, `k % 256 == 0`).
//   - m == 1: 256 CTAs (`8 cols/CTA`, `1` warp/col), 16 KiB LDS `xn_sh[k]`, single pass.
//   - 2 <= m <= 8: 128 CTAs (`16 cols/CTA`), 8 KiB LDS `xn_sh[m * 256]` (2 GDN heads/tile),
//     recomputing head RMSNorm per 256-elem k_base tile in L2 so intermediate xn never hits DRAM.
extern "C" __global__ void dequant_matmul_gguf_gdn_gated_rms_norm_q8_0(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long scan_off,
    unsigned long long z_off,
    unsigned long long gamma_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int head_dim,
    float eps,
    unsigned int use_sigmoid
) {
    if (m == 0ull || m > GGUF_GEMV_MAX_ROWS || head_dim != 128u || (k & 255ull) != 0ull) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    unsigned int m_u = (unsigned int)m;
    unsigned int k_u = (unsigned int)k;
    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (k / 32ull) * 34ull;
    const float inv_hd = 1.0f / 128.0f;

    __shared__ float xn_sh[4096];

    // Unified sub-block reduction across m = 1..=8 so M=1 AR and M=2..16 verify match 0-ULP.
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)wid;
    unsigned long long j1 = j0 + 8ull;
    unsigned long long rb0 = j0 * row_bytes;
    unsigned long long rb1 = j1 * row_bytes;
    float acc0[GGUF_GEMV_MAX_ROWS] = {0.0f};
    float acc1[GGUF_GEMV_MAX_ROWS] = {0.0f};

    for (unsigned long long k_base = 0ull; k_base < k; k_base += 256ull) {
        unsigned int total_rh = m_u * 2u;
        for (unsigned int idx = wid; idx < total_rh; idx += 8u) {
            unsigned int r = idx >> 1u;
            unsigned int lh = idx & 1u;
            unsigned long long row_h_base = (unsigned long long)r * k + k_base + (unsigned long long)(lh * 128u);
            float xv[4];
            float local_sum = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; ++t) {
                unsigned int i = lane + t * 32u;
                float v = arena[scan_off + row_h_base + i];
                xv[t] = v;
                local_sum += v;
            }
            float mean = row32_bcast_sum(local_sum) * inv_hd;
            float local_sq = 0.0f;
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; ++t) {
                float d = xv[t] - mean;
                local_sq += d * d;
            }
            float dev = row32_bcast_sum(local_sq);
            float inv_rms = 1.0f / sqrtf(dev * inv_hd + mean * mean + eps);
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; ++t) {
                unsigned int i = lane + t * 32u;
                float zv = arena[z_off + row_h_base + i];
                float nx = fminf(fmaxf(-zv, -88.0f), 88.0f);
                float g = use_sigmoid ? (1.0f / (1.0f + expf(nx))) : (zv / (1.0f + expf(nx)));
                xn_sh[r * 256u + lh * 128u + i] = xv[t] * inv_rms * arena[gamma_off + i] * g;
            }
        }
        __syncthreads();

        unsigned long long e0 = k_base + (unsigned long long)lane * 8ull;
        if (j0 < n) {
            unsigned long long base = rb0 + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                if (r < m_u) {
                    const float* xr = xn_sh + r * 256u + lane * 8u;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; ++t) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc0[r] = fmaf(d, sub, acc0[r]);
                }
            }
        }
        if (j1 < n) {
            unsigned long long base = rb1 + (e0 >> 5ull) * 34ull;
            float d = rd_f16_bits(arena, w_word, base);
            unsigned int q0, q1;
            rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
            float qf[8];
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
                qf[t] = (float)sx8(b);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                if (r < m_u) {
                    const float* xr = xn_sh + r * 256u + lane * 8u;
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int t = 0u; t < 8u; ++t) {
                        sub = fmaf(xr[t], qf[t], sub);
                    }
                    acc1[r] = fmaf(d, sub, acc1[r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
        if (r < m_u) {
            float s0 = row32_sum_fast(acc0[r]);
            float s1 = row32_sum_fast(acc1[r]);
            if (lane == 0u) {
                if (j0 < n) arena[out_off + (unsigned long long)r * n + j0] = s0;
                if (j1 < n) arena[out_off + (unsigned long long)r * n + j1] = s1;
            }
        }
    }
}

__device__ __forceinline__ void q5_k_unpack_warp_block(
    const float* __restrict__ arena,
    unsigned long long blk_w,
    unsigned int lane,
    unsigned int pair,
    unsigned int sub,
    unsigned int& qs_w,
    unsigned int& qh_w,
    float& dl0,
    float& ml0,
    float& dl1,
    float& ml1
) {
    qs_w = __float_as_uint(arena[blk_w + 12ull + (unsigned long long)lane]);
    unsigned int hdr_w = (lane < 12u) ? __float_as_uint(arena[blk_w + (unsigned long long)lane]) : 0u;
    unsigned int d_dm  = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 0, 32);
    unsigned int sc_w0 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 1, 32);
    unsigned int sc_w1 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 2, 32);
    unsigned int sc_w2 = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, 3, 32);
    qh_w = __shfl_sync(RLX_SHFL_ALL_LANES, hdr_w, (int)(4u + sub), 32);

    float d = f16_bits_to_f32(d_dm & 0xFFFFu);
    float dmin = f16_bits_to_f32(d_dm >> 16u);
    unsigned int p_lo = (pair & 1u) * 16u;
    unsigned int s_lo = sc_w0 >> p_lo;
    unsigned int s_mi = sc_w1 >> p_lo;
    unsigned int s_hi = sc_w2 >> p_lo;
    unsigned int sc0, mn0, sc1, mn1;
    if (pair < 2u) {
        sc0 = s_lo & 63u;
        mn0 = s_mi & 63u;
        sc1 = (s_lo >> 8u) & 63u;
        mn1 = (s_mi >> 8u) & 63u;
    } else {
        sc0 = (s_hi & 0xFu) | (((s_lo >> 6u) & 3u) << 4u);
        mn0 = ((s_hi >> 4u) & 0xFu) | (((s_mi >> 6u) & 3u) << 4u);
        sc1 = ((s_hi >> 8u) & 0xFu) | (((s_lo >> 14u) & 3u) << 4u);
        mn1 = ((s_hi >> 12u) & 0xFu) | (((s_mi >> 14u) & 3u) << 4u);
    }
    dl0 = d * (float)sc0;
    ml0 = dmin * (float)mn0;
    dl1 = d * (float)sc1;
    ml1 = dmin * (float)mn1;
}

// Fast coalesced u32 Q5_K multi-projection GEMM for 1 <= m <= 8 (8 KiB LDS shared x tile).
// Grid: (ceil((n0 + n1 + n2) / 8), 1, 1), Block: (256, 1, 1), k % 256 == 0.
extern "C" __global__ void dequant_matmul_gguf_q5_k_multi_tiled_fast(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long n2,
    unsigned long long x_off,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int m_u = (unsigned int)m;
    unsigned long long j = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp_id;
    unsigned long long total_n = n0 + n1 + n2;

    unsigned long long w_byte_off = w0_byte_off;
    unsigned long long out_off = out0_off;
    unsigned long long n_mat = n0;
    unsigned long long col = j;
    if (j >= n0 + n1) {
        w_byte_off = w2_byte_off;
        out_off = out2_off;
        n_mat = n2;
        col = j - n0 - n1;
    } else if (j >= n0) {
        w_byte_off = w1_byte_off;
        out_off = out1_off;
        n_mat = n1;
        col = j - n0;
    }

    unsigned long long blocks_per_row = k >> 8ull;
    unsigned long long w_word = w_byte_off >> 2ull;
    unsigned long long row_w = col * blocks_per_row * 44ull;
    unsigned int pair = lane >> 3u;
    unsigned int sub = lane & 7u;
    unsigned int l0 = sub * 4u;
    unsigned int bit0 = pair * 2u;
    unsigned int bit1 = bit0 + 1u;
    unsigned int x_base0 = pair * 64u + l0;
    unsigned int x_base1 = x_base0 + 32u;
    bool x4 = (x_off & 3ull) == 0ull;

    __shared__ float x_sh[8u * 256u];
    float acc[8];
    #pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
        acc[r] = 0.0f;
    }

    unsigned int total_f4 = m_u * 64u;
    for (unsigned long long blk = 0ull; blk < blocks_per_row; ++blk) {
        unsigned long long x_blk = x_off + blk * 256ull;
        if (tid < total_f4) {
            unsigned int r_x = tid >> 6u;
            unsigned int c4 = (tid & 63u) << 2u;
            if (x4) {
                *reinterpret_cast<float4*>(x_sh + r_x * 256u + c4) =
                    *reinterpret_cast<const float4*>(arena + x_blk + (unsigned long long)r_x * k + (unsigned long long)c4);
            } else {
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; ++t) {
                    x_sh[r_x * 256u + c4 + t] =
                        arena[x_blk + (unsigned long long)r_x * k + (unsigned long long)(c4 + t)];
                }
            }
        }
        unsigned int tid2 = tid + 256u;
        if (tid2 < total_f4) {
            unsigned int r_x = tid2 >> 6u;
            unsigned int c4 = (tid2 & 63u) << 2u;
            if (x4) {
                *reinterpret_cast<float4*>(x_sh + r_x * 256u + c4) =
                    *reinterpret_cast<const float4*>(arena + x_blk + (unsigned long long)r_x * k + (unsigned long long)c4);
            } else {
                #pragma unroll
                for (unsigned int t = 0u; t < 4u; ++t) {
                    x_sh[r_x * 256u + c4 + t] =
                        arena[x_blk + (unsigned long long)r_x * k + (unsigned long long)(c4 + t)];
                }
            }
        }
        __syncthreads();

        if (j < total_n) {
            unsigned long long blk_w = w_word + row_w + blk * 44ull;
            unsigned int qs_w, qh_w;
            float dl0, ml0, dl1, ml1;
            q5_k_unpack_warp_block(arena, blk_w, lane, pair, sub, qs_w, qh_w, dl0, ml0, dl1, ml1);

            float w0[4], w1[4];
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; ++t) {
                unsigned int qb = (qs_w >> (t * 8u)) & 0xFFu;
                unsigned int qhb = (qh_w >> (t * 8u)) & 0xFFu;
                unsigned int q0 = (qb & 0x0Fu) | (((qhb >> bit0) & 1u) << 4u);
                unsigned int q1 = (qb >> 4u) | (((qhb >> bit1) & 1u) << 4u);
                w0[t] = dl0 * (float)q0 - ml0;
                w1[t] = dl1 * (float)q1 - ml1;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < 8u; ++r) {
                if (r < m_u) {
                    float4 xv0 = *reinterpret_cast<const float4*>(x_sh + r * 256u + x_base0);
                    float4 xv1 = *reinterpret_cast<const float4*>(x_sh + r * 256u + x_base1);
                    acc[r] = fmaf(w0[0], xv0.x, acc[r]);
                    acc[r] = fmaf(w0[1], xv0.y, acc[r]);
                    acc[r] = fmaf(w0[2], xv0.z, acc[r]);
                    acc[r] = fmaf(w0[3], xv0.w, acc[r]);
                    acc[r] = fmaf(w1[0], xv1.x, acc[r]);
                    acc[r] = fmaf(w1[1], xv1.y, acc[r]);
                    acc[r] = fmaf(w1[2], xv1.z, acc[r]);
                    acc[r] = fmaf(w1[3], xv1.w, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    if (j < total_n) {
        #pragma unroll
        for (unsigned int r = 0u; r < 8u; ++r) {
            if (r < m_u) {
                float sum = row32_sum_fast(acc[r]);
                if (lane == 0u) {
                    arena[out_off + (unsigned long long)r * n_mat + col] = sum;
                }
            }
        }
    }
}

__device__ __forceinline__ void q6_k_unpack_warp_block(
    const unsigned short* __restrict__ w16,
    unsigned int lane,
    unsigned int h,
    unsigned int sl,
    float& ds0,
    float& ds1,
    float& ds2,
    float& ds3,
    int& q1a,
    int& q2a,
    int& q3a,
    int& q4a,
    int& q1b,
    int& q2b,
    int& q3b,
    int& q4b
) {
    unsigned int ql0_u16 = (unsigned int)w16[h * 32u + sl];
    unsigned int ql1_u16 = (unsigned int)w16[h * 32u + 16u + sl];
    unsigned int qh_u16  = (unsigned int)w16[64u + h * 16u + sl];
    unsigned int sc_d    = (lane < 9u) ? (unsigned int)w16[96u + lane] : 0u;

    unsigned int d_bits = __shfl_sync(RLX_SHFL_ALL_LANES, sc_d, 8, 32);
    unsigned int s01    = __shfl_sync(RLX_SHFL_ALL_LANES, sc_d, (int)(h * 4u + 0u), 32);
    unsigned int s23    = __shfl_sync(RLX_SHFL_ALL_LANES, sc_d, (int)(h * 4u + 1u), 32);
    unsigned int s45    = __shfl_sync(RLX_SHFL_ALL_LANES, sc_d, (int)(h * 4u + 2u), 32);
    unsigned int s67    = __shfl_sync(RLX_SHFL_ALL_LANES, sc_d, (int)(h * 4u + 3u), 32);

    unsigned int sh_sc = (sl >> 3u) * 8u;
    float d_f = f16_bits_to_f32(d_bits);
    ds0 = d_f * (float)sx8((s01 >> sh_sc) & 0xFFu);
    ds1 = d_f * (float)sx8((s23 >> sh_sc) & 0xFFu);
    ds2 = d_f * (float)sx8((s45 >> sh_sc) & 0xFFu);
    ds3 = d_f * (float)sx8((s67 >> sh_sc) & 0xFFu);

    unsigned int lo0a = ql0_u16 & 0xFFu;
    unsigned int lo1a = ql1_u16 & 0xFFu;
    unsigned int qhba = qh_u16 & 0xFFu;
    q1a = (int)((lo0a & 0x0Fu) | ((qhba & 3u) << 4u)) - 32;
    q2a = (int)((lo1a & 0x0Fu) | (((qhba >> 2u) & 3u) << 4u)) - 32;
    q3a = (int)((lo0a >> 4u) | (((qhba >> 4u) & 3u) << 4u)) - 32;
    q4a = (int)((lo1a >> 4u) | (((qhba >> 6u) & 3u) << 4u)) - 32;

    unsigned int lo0b = ql0_u16 >> 8u;
    unsigned int lo1b = ql1_u16 >> 8u;
    unsigned int qhbb = qh_u16 >> 8u;
    q1b = (int)((lo0b & 0x0Fu) | ((qhbb & 3u) << 4u)) - 32;
    q2b = (int)((lo1b & 0x0Fu) | (((qhbb >> 2u) & 3u) << 4u)) - 32;
    q3b = (int)((lo0b >> 4u) | (((qhbb >> 4u) & 3u) << 4u)) - 32;
    q4b = (int)((lo1b >> 4u) | (((qhbb >> 6u) & 3u) << 4u)) - 32;
}

// Fast coalesced u16 Q6_K (k=256) HC-up + Qwen4HcMixCollapse for 1 <= m <= 8 (8 KiB LDS x_sh).
// Grid: (ceil(d / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_hc_collapse_q6_k_k256_tiled_fast(
    float* arena,
    unsigned long long m,
    unsigned long long d,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long xn_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;

    __shared__ float x_sh[GGUF_GEMV_MAX_ROWS * 256u];
    if ((x_off & 3ull) == 0ull) {
        unsigned int total4 = m_u * 64u;
        for (unsigned int idx4 = tid; idx4 < total4; idx4 += blockDim.x) {
            reinterpret_cast<float4*>(x_sh)[idx4] =
                reinterpret_cast<const float4*>(arena + x_off)[idx4];
        }
    } else {
        unsigned int total_x = m_u * 256u;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            x_sh[idx] = arena[x_off + idx];
        }
    }
    __syncthreads();

    unsigned long long di = (unsigned long long)blockIdx.x * 8ull + (unsigned long long)warp;
    if (di >= d) return;

    unsigned int h = lane >> 4u;
    unsigned int sl = lane & 15u;
    unsigned int dst0 = h * 128u + sl * 2u;
    const unsigned short* w_u16_base = reinterpret_cast<const unsigned short*>(arena) + (w_byte_off >> 1ull);

    float out_acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
    #pragma nounroll
    for (unsigned int h_idx = 0u; h_idx < 4u; ++h_idx) {
        const unsigned short* w16 = w_u16_base + ((unsigned long long)h_idx * d + di) * 105ull;
        float ds0, ds1, ds2, ds3;
        int q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b;
        q6_k_unpack_warp_block(w16, lane, h, sl, ds0, ds1, ds2, ds3, q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b);

        float wf1a = ds0 * (float)q1a, wf1b = ds0 * (float)q1b;
        float wf2a = ds1 * (float)q2a, wf2b = ds1 * (float)q2b;
        float wf3a = ds2 * (float)q3a, wf3b = ds2 * (float)q3b;
        float wf4a = ds3 * (float)q4a, wf4b = ds3 * (float)q4b;

        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
            if (r < m_u) {
                const float* xr = x_sh + r * 256u + dst0;
                float2 x1 = *reinterpret_cast<const float2*>(xr);
                float2 x2 = *reinterpret_cast<const float2*>(xr + 32u);
                float2 x3 = *reinterpret_cast<const float2*>(xr + 64u);
                float2 x4 = *reinterpret_cast<const float2*>(xr + 96u);
                float val = fmaf(wf1a, x1.x, wf1b * x1.y);
                val = fmaf(wf2a, x2.x, fmaf(wf2b, x2.y, val));
                val = fmaf(wf3a, x3.x, fmaf(wf3b, x3.y, val));
                val = fmaf(wf4a, x4.x, fmaf(wf4b, x4.y, val));
                float sum = row32_sum_fast(val);
                if (lane == 0u) {
                    float sig = 1.0f / (1.0f + expf(-sum));
                    out_acc[r] += arena[xn_off + ((unsigned long long)r * 4ull + (unsigned long long)h_idx) * d + di] * sig;
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
            if (r < m_u) {
                arena[out_off + (unsigned long long)r * d + di] = out_acc[r] * 0.25f;
            }
        }
    }
}

static __device__ __forceinline__ unsigned short rlx_f32_to_f16_bits(float v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
    union {
        _Float16 h;
        unsigned short u;
    } x;
    x.h = (_Float16)v;
    return x.u;
#else
    __half h = __float2half_rn(v);
    return *reinterpret_cast<const unsigned short*>(&h);
#endif
}

static __device__ __forceinline__ float rlx_f16_bits_to_f32(unsigned short u) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
    union {
        _Float16 h;
        unsigned short u;
    } x;
    x.u = u;
    return (float)x.h;
#else
    __half h = *reinterpret_cast<const __half*>(&u);
    return __half2float(h);
#endif
}

static __device__ __forceinline__ unsigned int rlx_q4_clamp_biased(float v) {
    int q = (int)rintf(v);
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return (unsigned int)(q + 8);
}

static __device__ __forceinline__ float rlx_lmhead_q6_k_dot_row(
    const unsigned short* w_u16_base,
    const float* x_row,
    unsigned long long n_sb,
    unsigned long long j,
    unsigned int lane,
    unsigned int h,
    unsigned int sl,
    unsigned int local_x_off
) {
    float acc = 0.0f;
    for (unsigned long long sb = 0ull; sb < n_sb; ++sb) {
        const unsigned short* w16 = w_u16_base + (j * n_sb + sb) * 105ull;
        float ds0, ds1, ds2, ds3;
        int q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b;
        q6_k_unpack_warp_block(w16, lane, h, sl, ds0, ds1, ds2, ds3, q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b);

        const float* xr = x_row + sb * 256ull + (unsigned long long)local_x_off;
        float x1a = xr[0], x1b = xr[1];
        float x2a = xr[32], x2b = xr[33];
        float x3a = xr[64], x3b = xr[65];
        float x4a = xr[96], x4b = xr[97];

        acc = fmaf(ds0, fmaf((float)q1a, x1a, (float)q1b * x1b), acc);
        acc = fmaf(ds1, fmaf((float)q2a, x2a, (float)q2b * x2b), acc);
        acc = fmaf(ds2, fmaf((float)q3a, x3a, (float)q3b * x3b), acc);
        acc = fmaf(ds3, fmaf((float)q4a, x4a, (float)q4b * x4b), acc);
    }
    return row32_sum_fast(acc);
}

static __device__ __forceinline__ void rlx_q6_k_pack_q4_64_sb(
    const float* arena,
    unsigned long long w_byte_off,
    unsigned short* q4_scales,
    unsigned int* q4_qs,
    unsigned long long j,
    unsigned long long sb,
    unsigned long long n_sb,
    unsigned int lane,
    float* err_sq_out,
    float* w_sq_out
) {
    unsigned int h = lane >> 4u;
    unsigned int sl = lane & 15u;

    const unsigned short* w16 = reinterpret_cast<const unsigned short*>(arena)
        + (w_byte_off >> 1ull)
        + (j * n_sb + sb) * 105ull;

    float ds0, ds1, ds2, ds3;
    int q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b;
    q6_k_unpack_warp_block(w16, lane, h, sl, ds0, ds1, ds2, ds3, q1a, q2a, q3a, q4a, q1b, q2b, q3b, q4b);

    float w1a = ds0 * (float)q1a, w1b = ds0 * (float)q1b;
    float w2a = ds1 * (float)q2a, w2b = ds1 * (float)q2b;
    float w3a = ds2 * (float)q3a, w3b = ds2 * (float)q3b;
    float w4a = ds3 * (float)q4a, w4b = ds3 * (float)q4b;

    float amax01 = fmaxf(fmaxf(fabsf(w1a), fabsf(w1b)), fmaxf(fabsf(w2a), fabsf(w2b)));
    float amax23 = fmaxf(fmaxf(fabsf(w3a), fabsf(w3b)), fmaxf(fabsf(w4a), fabsf(w4b)));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax01 = fmaxf(amax01, __shfl_xor_sync(RLX_SHFL_ALL_LANES, amax01, off, 32));
        amax23 = fmaxf(amax23, __shfl_xor_sync(RLX_SHFL_ALL_LANES, amax23, off, 32));
    }

    unsigned short hs01 = rlx_f32_to_f16_bits(amax01 * (1.0f / 7.0f));
    unsigned short hs23 = rlx_f32_to_f16_bits(amax23 * (1.0f / 7.0f));
    float s01 = rlx_f16_bits_to_f32(hs01);
    float s23 = rlx_f16_bits_to_f32(hs23);
    float inv01 = (s01 > 0.0f) ? (1.0f / s01) : 0.0f;
    float inv23 = (s23 > 0.0f) ? (1.0f / s23) : 0.0f;

    if (sl == 0u) {
        unsigned long long s_base = (j * n_sb + sb) * 4ull + (unsigned long long)(h * 2u);
        q4_scales[s_base + 0ull] = hs01;
        q4_scales[s_base + 1ull] = hs23;
    }

    unsigned int c1a = rlx_q4_clamp_biased(w1a * inv01);
    unsigned int c1b = rlx_q4_clamp_biased(w1b * inv01);
    unsigned int c2a = rlx_q4_clamp_biased(w2a * inv01);
    unsigned int c2b = rlx_q4_clamp_biased(w2b * inv01);
    unsigned int c3a = rlx_q4_clamp_biased(w3a * inv23);
    unsigned int c3b = rlx_q4_clamp_biased(w3b * inv23);
    unsigned int c4a = rlx_q4_clamp_biased(w4a * inv23);
    unsigned int c4b = rlx_q4_clamp_biased(w4b * inv23);

    unsigned int packed =
          (c1a << 0u) | (c1b << 4u) | (c2a << 8u) | (c2b << 12u)
        | (c3a << 16u) | (c3b << 20u) | (c4a << 24u) | (c4b << 28u);

    q4_qs[(j * n_sb + sb) * 32ull + (unsigned long long)lane] = packed;

    if (err_sq_out != nullptr && w_sq_out != nullptr) {
        float e1a = w1a - s01 * (float)((int)c1a - 8);
        float e1b = w1b - s01 * (float)((int)c1b - 8);
        float e2a = w2a - s01 * (float)((int)c2a - 8);
        float e2b = w2b - s01 * (float)((int)c2b - 8);
        float e3a = w3a - s23 * (float)((int)c3a - 8);
        float e3b = w3b - s23 * (float)((int)c3b - 8);
        float e4a = w4a - s23 * (float)((int)c4a - 8);
        float e4b = w4b - s23 * (float)((int)c4b - 8);

        float sq_err = e1a * e1a + e1b * e1b + e2a * e2a + e2b * e2b
                     + e3a * e3a + e3b * e3b + e4a * e4a + e4b * e4b;
        float sq_w = w1a * w1a + w1b * w1b + w2a * w2a + w2b * w2b
                   + w3a * w3a + w3b * w3b + w4a * w4a + w4b * w4b;

        float w_err = row32_sum_fast(sq_err);
        float w_nrm = row32_sum_fast(sq_w);
        if (lane == 0u) {
            atomicAdd(&err_sq_out[j], w_err);
            atomicAdd(&w_sq_out[j], w_nrm);
        }
    }
}

// Quantize Q6_K [n, k] weights into Q4_64 (symmetric signed 4-bit [-7..+7] biased by +8)
// in warp-native (h, sl) order so screen reads 100% coalesced 128B warp lines.
// q4_scales: f16_u16[n, k/64], q4_qs: uint32_t[n, k/8].
// Grid: (n, k / 256, 1), Block: (32, 1, 1).
extern "C" __global__ void dequant_q6_k_to_q4_64(
    const float* arena,
    unsigned long long w_byte_off,
    unsigned short* q4_scales,
    unsigned int* q4_qs,
    unsigned long long n,
    unsigned long long k
) {
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned long long sb = (unsigned long long)blockIdx.y;
    unsigned long long n_sb = k >> 8ull;
    if (j >= n || sb >= n_sb) return;
    rlx_q6_k_pack_q4_64_sb(arena, w_byte_off, q4_scales, q4_qs, j, sb, n_sb, threadIdx.x, nullptr, nullptr);
}

// Quantize Q6_K [n, k] into Q4_64 and accumulate squared row quantization error and weight norms.
// Caller must zero-initialize `err_sq_out[n]` and `w_sq_out[n]` beforehand, then call
// `dequant_lmhead_finalize_row_norms`.
// Grid: (n, k / 256, 1), Block: (32, 1, 1).
extern "C" __global__ void dequant_q6_k_to_q4_64_with_norms(
    const float* arena,
    unsigned long long w_byte_off,
    unsigned short* q4_scales,
    unsigned int* q4_qs,
    float* err_sq_out,
    float* w_sq_out,
    unsigned long long n,
    unsigned long long k
) {
    unsigned long long j = (unsigned long long)blockIdx.x;
    unsigned long long sb = (unsigned long long)blockIdx.y;
    unsigned long long n_sb = k >> 8ull;
    if (j >= n || sb >= n_sb) return;
    rlx_q6_k_pack_q4_64_sb(arena, w_byte_off, q4_scales, q4_qs, j, sb, n_sb, threadIdx.x, err_sq_out, w_sq_out);
}

// Take elementwise sqrtf on accumulated squared norms for `n` vocabulary rows.
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_lmhead_finalize_row_norms(
    float* err_norms,
    float* w_norms,
    unsigned long long n
) {
    unsigned long long j = (unsigned long long)blockIdx.x * 256ull + (unsigned long long)threadIdx.x;
    if (j >= n) return;
    err_norms[j] = sqrtf(fmaxf(0.0f, err_norms[j]));
    w_norms[j] = sqrtf(fmaxf(0.0f, w_norms[j]));
}

// 4-bit Q4_64 candidate screen for large-vocab lm_head (1 <= m <= 8, k % 256 == 0).
// Uses dynamic shared memory: m * k * sizeof(u16) when <= 32768 bytes, else m * 256 * sizeof(u16).
// Grid: (ceil(n / 32), 1, 1), Block: (256, 1, 1) (8 warps, 4 rows per warp).
extern "C" __global__ void dequant_matmul_gguf_lmhead_q4_64_screen(
    float* arena,
    const unsigned char* q4_buf,
    unsigned long long qs_byte_off,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long out_scores_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int m_u = (unsigned int)m;
    if (m_u == 0u || m_u > GGUF_GEMV_MAX_ROWS) return;

    extern __shared__ unsigned short x_dyn_sh[];
    const unsigned short* q4_scales = reinterpret_cast<const unsigned short*>(q4_buf);
    const unsigned int* q4_qs = reinterpret_cast<const unsigned int*>(q4_buf + qs_byte_off);

    unsigned int h = lane >> 4u;
    unsigned int sl = lane & 15u;
    unsigned int local_x_off = h * 128u + sl * 2u;
    unsigned long long n_sb = k >> 8ull;
    bool full_x_lds = (m * k * 2ull) <= 32768ull;

    if (full_x_lds) {
        unsigned int total_x = m_u * (unsigned int)k;
        for (unsigned int idx = tid; idx < total_x; idx += blockDim.x) {
            unsigned int r = idx / (unsigned int)k;
            unsigned int c = idx % (unsigned int)k;
            x_dyn_sh[idx] = rlx_f32_to_f16_bits(arena[x_off + (unsigned long long)r * k + (unsigned long long)c]);
        }
        __syncthreads();

        for (unsigned int rc = 0u; rc < 4u; ++rc) {
            unsigned long long j = (unsigned long long)blockIdx.x * 32ull
                + (unsigned long long)warp * 4ull + (unsigned long long)rc;
            float acc[GGUF_GEMV_MAX_ROWS] = {0.0f};
            if (j < n) {
                unsigned long long row_sb_base = j * n_sb;
                for (unsigned long long sb = 0ull; sb < n_sb; ++sb) {
                    unsigned long long s_base = (row_sb_base + sb) * 4ull + (unsigned long long)(h * 2u);
                    float s01 = rlx_f16_bits_to_f32(q4_scales[s_base + 0ull]);
                    float s23 = rlx_f16_bits_to_f32(q4_scales[s_base + 1ull]);
                    unsigned int packed = q4_qs[(row_sb_base + sb) * 32ull + (unsigned long long)lane];

                    float w1a = s01 * (float)((int)((packed >> 0u) & 0xFu) - 8);
                    float w1b = s01 * (float)((int)((packed >> 4u) & 0xFu) - 8);
                    float w2a = s01 * (float)((int)((packed >> 8u) & 0xFu) - 8);
                    float w2b = s01 * (float)((int)((packed >> 12u) & 0xFu) - 8);
                    float w3a = s23 * (float)((int)((packed >> 16u) & 0xFu) - 8);
                    float w3b = s23 * (float)((int)((packed >> 20u) & 0xFu) - 8);
                    float w4a = s23 * (float)((int)((packed >> 24u) & 0xFu) - 8);
                    float w4b = s23 * (float)((int)((packed >> 28u) & 0xFu) - 8);

                    unsigned int sb_x = (unsigned int)(sb * 256ull) + local_x_off;
                    #pragma unroll
                    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                        if (r < m_u) {
                            const unsigned short* xr = x_dyn_sh + r * (unsigned int)k + sb_x;
                            float val = fmaf(w1a, rlx_f16_bits_to_f32(xr[0]), w1b * rlx_f16_bits_to_f32(xr[1]));
                            val = fmaf(w2a, rlx_f16_bits_to_f32(xr[32]), fmaf(w2b, rlx_f16_bits_to_f32(xr[33]), val));
                            val = fmaf(w3a, rlx_f16_bits_to_f32(xr[64]), fmaf(w3b, rlx_f16_bits_to_f32(xr[65]), val));
                            val = fmaf(w4a, rlx_f16_bits_to_f32(xr[96]), fmaf(w4b, rlx_f16_bits_to_f32(xr[97]), val));
                            acc[r] += val;
                        }
                    }
                }
            }
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                if (r < m_u) {
                    float sum = row32_sum_fast(acc[r]);
                    if (lane == 0u && j < n) {
                        arena[out_scores_off + (unsigned long long)r * n + j] = sum;
                    }
                }
            }
        }
    } else {
        float acc_c[4][GGUF_GEMV_MAX_ROWS];
        #pragma unroll
        for (unsigned int rc = 0u; rc < 4u; ++rc) {
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                acc_c[rc][r] = 0.0f;
            }
        }
        unsigned int total_tile_x = m_u * 256u;
        for (unsigned long long sb = 0ull; sb < n_sb; ++sb) {
            for (unsigned int idx = tid; idx < total_tile_x; idx += blockDim.x) {
                unsigned int r = idx >> 8u;
                unsigned int c = idx & 255u;
                x_dyn_sh[idx] = rlx_f32_to_f16_bits(arena[x_off + (unsigned long long)r * k + sb * 256ull + (unsigned long long)c]);
            }
            __syncthreads();

            for (unsigned int rc = 0u; rc < 4u; ++rc) {
                unsigned long long j = (unsigned long long)blockIdx.x * 32ull
                    + (unsigned long long)warp * 4ull + (unsigned long long)rc;
                if (j < n) {
                    unsigned long long row_sb = j * n_sb + sb;
                    unsigned long long s_base = row_sb * 4ull + (unsigned long long)(h * 2u);
                    float s01 = rlx_f16_bits_to_f32(q4_scales[s_base + 0ull]);
                    float s23 = rlx_f16_bits_to_f32(q4_scales[s_base + 1ull]);
                    unsigned int packed = q4_qs[row_sb * 32ull + (unsigned long long)lane];

                    float w1a = s01 * (float)((int)((packed >> 0u) & 0xFu) - 8);
                    float w1b = s01 * (float)((int)((packed >> 4u) & 0xFu) - 8);
                    float w2a = s01 * (float)((int)((packed >> 8u) & 0xFu) - 8);
                    float w2b = s01 * (float)((int)((packed >> 12u) & 0xFu) - 8);
                    float w3a = s23 * (float)((int)((packed >> 16u) & 0xFu) - 8);
                    float w3b = s23 * (float)((int)((packed >> 20u) & 0xFu) - 8);
                    float w4a = s23 * (float)((int)((packed >> 24u) & 0xFu) - 8);
                    float w4b = s23 * (float)((int)((packed >> 28u) & 0xFu) - 8);

                    #pragma unroll
                    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                        if (r < m_u) {
                            const unsigned short* xr = x_dyn_sh + r * 256u + local_x_off;
                            float val = fmaf(w1a, rlx_f16_bits_to_f32(xr[0]), w1b * rlx_f16_bits_to_f32(xr[1]));
                            val = fmaf(w2a, rlx_f16_bits_to_f32(xr[32]), fmaf(w2b, rlx_f16_bits_to_f32(xr[33]), val));
                            val = fmaf(w3a, rlx_f16_bits_to_f32(xr[64]), fmaf(w3b, rlx_f16_bits_to_f32(xr[65]), val));
                            val = fmaf(w4a, rlx_f16_bits_to_f32(xr[96]), fmaf(w4b, rlx_f16_bits_to_f32(xr[97]), val));
                            acc_c[rc][r] += val;
                        }
                    }
                }
            }
            __syncthreads();
        }
        for (unsigned int rc = 0u; rc < 4u; ++rc) {
            unsigned long long j = (unsigned long long)blockIdx.x * 32ull
                + (unsigned long long)warp * 4ull + (unsigned long long)rc;
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; ++r) {
                if (r < m_u) {
                    float sum = row32_sum_fast(acc_c[rc][r]);
                    if (lane == 0u && j < n) {
                        arena[out_scores_off + (unsigned long long)r * n + j] = sum;
                    }
                }
            }
        }
    }
}

// Pick top-2 candidates per slice of `scores[m, n]` -> `512` candidate indices per row.
// Grid: (256, m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_pick_top2(
    float* arena,
    unsigned long long n,
    unsigned long long scores_off,
    unsigned long long cand_idx_off,
    unsigned long long cand_stride
) {
    unsigned int tid = threadIdx.x;
    unsigned int slice_id = blockIdx.x;
    unsigned int row = blockIdx.y;
    unsigned long long slice = (n + 255ull) >> 8ull;
    unsigned long long start = (unsigned long long)slice_id * slice;
    unsigned long long end = start + slice;
    if (end > n) end = n;

    float v1 = -3.4028235e38f;
    unsigned int i1 = 0xFFFFFFFFu;
    float v2 = -3.4028235e38f;
    unsigned int i2 = 0xFFFFFFFFu;

    unsigned long long row_base = scores_off + (unsigned long long)row * n;
    for (unsigned long long idx = start + (unsigned long long)tid; idx < end; idx += 256ull) {
        float v = arena[row_base + idx];
        unsigned int ui = (unsigned int)idx;
        if (i1 == 0xFFFFFFFFu || v > v1 || (v == v1 && ui < i1)) {
            v2 = v1;
            i2 = i1;
            v1 = v;
            i1 = ui;
        } else if (i2 == 0xFFFFFFFFu || v > v2 || (v == v2 && ui < i2)) {
            v2 = v;
            i2 = ui;
        }
    }

    __shared__ float s_v1[256];
    __shared__ unsigned int s_i1[256];
    __shared__ float s_v2[256];
    __shared__ unsigned int s_i2[256];
    s_v1[tid] = v1;
    s_i1[tid] = i1;
    s_v2[tid] = v2;
    s_i2[tid] = i2;
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float av1 = s_v1[tid], av2 = s_v2[tid];
            unsigned int ai1 = s_i1[tid], ai2 = s_i2[tid];

            float bv1 = s_v1[tid + off];
            unsigned int bi1 = s_i1[tid + off];
            if (bi1 != 0xFFFFFFFFu) {
                if (ai1 == 0xFFFFFFFFu || bv1 > av1 || (bv1 == av1 && bi1 < ai1)) {
                    av2 = av1; ai2 = ai1; av1 = bv1; ai1 = bi1;
                } else if (ai2 == 0xFFFFFFFFu || bv1 > av2 || (bv1 == av2 && bi1 < ai2)) {
                    av2 = bv1; ai2 = bi1;
                }
            }

            float bv2 = s_v2[tid + off];
            unsigned int bi2 = s_i2[tid + off];
            if (bi2 != 0xFFFFFFFFu) {
                if (ai1 == 0xFFFFFFFFu || bv2 > av1 || (bv2 == av1 && bi2 < ai1)) {
                    av2 = av1; ai2 = ai1; av1 = bv2; ai1 = bi2;
                } else if (ai2 == 0xFFFFFFFFu || bv2 > av2 || (bv2 == av2 && bi2 < ai2)) {
                    av2 = bv2; ai2 = bi2;
                }
            }

            s_v1[tid] = av1;
            s_i1[tid] = ai1;
            s_v2[tid] = av2;
            s_i2[tid] = ai2;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        unsigned int out0 = (s_i1[0] == 0xFFFFFFFFu) ? 0u : s_i1[0];
        unsigned int out1 = (s_i2[0] == 0xFFFFFFFFu) ? out0 : s_i2[0];
        unsigned int* dst = reinterpret_cast<unsigned int*>(arena) + cand_idx_off + (unsigned long long)row * cand_stride;
        dst[slice_id * 2u + 0u] = out0;
        dst[slice_id * 2u + 1u] = out1;
    }
}

// Exact Q6_K evaluation on `num_cands` (512) candidates per row, writing 16 block partials per row.
// Grid: (16, m, 1), Block: (256, 1, 1) (8 warps, 4 candidates per warp).
extern "C" __global__ void dequant_matmul_gguf_lmhead_q6_k_verify(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long cand_idx_off,
    unsigned long long cand_stride,
    unsigned long long num_cands,
    unsigned long long part_val_off,
    unsigned long long part_idx_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int row = blockIdx.y;

    unsigned int h = lane >> 4u;
    unsigned int sl = lane & 15u;
    unsigned int local_x_off = h * 128u + sl * 2u;
    unsigned long long n_sb = k >> 8ull;
    const unsigned short* w_u16_base = reinterpret_cast<const unsigned short*>(arena) + (w_byte_off >> 1ull);
    const unsigned int* cands = reinterpret_cast<const unsigned int*>(arena) + cand_idx_off + (unsigned long long)row * cand_stride;
    const float* x_row = arena + x_off + (unsigned long long)row * k;

    float best_v = -3.4028235e38f;
    unsigned int best_j = 0xFFFFFFFFu;

    unsigned long long c_base = (unsigned long long)blockIdx.x * 32ull + (unsigned long long)warp * 4ull;
    for (unsigned long long ci = 0ull; ci < 4ull; ++ci) {
        unsigned long long idx_pos = c_base + ci;
        if (idx_pos >= num_cands) continue;
        unsigned int j = cands[idx_pos];
        if ((unsigned long long)j >= n) continue;
        float sum = rlx_lmhead_q6_k_dot_row(w_u16_base, x_row, n_sb, (unsigned long long)j, lane, h, sl, local_x_off);
        if (lane == 0u) {
            if (best_j == 0xFFFFFFFFu || sum > best_v || (sum == best_v && j < best_j)) {
                best_v = sum;
                best_j = j;
            }
        }
    }

    __shared__ float s_v[8];
    __shared__ unsigned int s_j[8];
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_j[warp] = best_j;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -3.4028235e38f;
        unsigned int fj = 0xFFFFFFFFu;
        for (unsigned int w = 0u; w < 8u; ++w) {
            unsigned int jw = s_j[w];
            float vw = s_v[w];
            if (jw != 0xFFFFFFFFu && (fj == 0xFFFFFFFFu || vw > fv || (vw == fv && jw < fj))) {
                fv = vw;
                fj = jw;
            }
        }
        arena[part_val_off + (unsigned long long)row * 16ull + (unsigned long long)blockIdx.x] = fv;
        reinterpret_cast<unsigned int*>(arena)[part_idx_off + (unsigned long long)row * 16ull + (unsigned long long)blockIdx.x] = fj;
    }
}

// Compute per-row L2 norms of f16-quantized activations and (x - f16(x)) error.
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_x_norms(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long x_l2_off,
    unsigned long long x_err_off
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if ((unsigned long long)row >= m) return;

    const float* xr = arena + x_off + (unsigned long long)row * k;
    float l2_sq = 0.0f;
    float err_sq = 0.0f;
    for (unsigned long long c = (unsigned long long)tid; c < k; c += 256ull) {
        float xv = xr[c];
        float xf16 = rlx_f16_bits_to_f32(rlx_f32_to_f16_bits(xv));
        float dx = xv - xf16;
        l2_sq = fmaf(xf16, xf16, l2_sq);
        err_sq = fmaf(dx, dx, err_sq);
    }

    __shared__ float s_l2[256];
    __shared__ float s_err[256];
    s_l2[tid] = l2_sq;
    s_err[tid] = err_sq;
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_l2[tid] += s_l2[tid + off];
            s_err[tid] += s_err[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        arena[x_l2_off + (unsigned long long)row] = sqrtf(fmaxf(0.0f, s_l2[0]));
        arena[x_err_off + (unsigned long long)row] = sqrtf(fmaxf(0.0f, s_err[0]));
    }
}

static __device__ __forceinline__ float rlx_lmhead_row_delta(
    float err_nrm,
    float w_nrm,
    float x_l2,
    float x_err
) {
    float base = fmaf(err_nrm, x_l2, w_nrm * x_err);
    return fmaf(1e-4f * w_nrm, x_l2, base) + 1e-5f;
}

// Phase 1 of certified lower-bound reduction: compute max(score[j] - delta[j]) per slice.
// Grid: (256, m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_cert_bounds_p1(
    float* arena,
    const float* err_norms,
    const float* w_norms,
    unsigned long long n,
    unsigned long long scores_off,
    unsigned long long x_l2_off,
    unsigned long long x_err_off,
    unsigned long long part_lb_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int slice_id = blockIdx.x;
    unsigned int row = blockIdx.y;
    unsigned long long slice = (n + 255ull) >> 8ull;
    unsigned long long start = (unsigned long long)slice_id * slice;
    unsigned long long end = start + slice;
    if (end > n) end = n;

    float x_l2 = arena[x_l2_off + (unsigned long long)row];
    float x_err = arena[x_err_off + (unsigned long long)row];
    unsigned long long row_base = scores_off + (unsigned long long)row * n;

    float best_lb = -3.4028235e38f;
    for (unsigned long long idx = start + (unsigned long long)tid; idx < end; idx += 256ull) {
        float sc = arena[row_base + idx];
        float lb = sc - rlx_lmhead_row_delta(err_norms[idx], w_norms[idx], x_l2, x_err);
        if (lb > best_lb) best_lb = lb;
    }

    __shared__ float s_lb[256];
    s_lb[tid] = best_lb;
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off && s_lb[tid + off] > s_lb[tid]) {
            s_lb[tid] = s_lb[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        arena[part_lb_off + (unsigned long long)row * 256ull + (unsigned long long)slice_id] = s_lb[0];
    }
}

// Phase 2 of certified lower-bound reduction: reduce 256 slice LBs -> best_lb[row] and reset cand_count[row] = 0.
// Grid: (1, m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_cert_bounds_p2(
    float* arena,
    unsigned long long part_lb_off,
    unsigned long long best_lb_off,
    unsigned long long cand_count_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int row = blockIdx.y;
    __shared__ float s_lb[256];
    s_lb[tid] = arena[part_lb_off + (unsigned long long)row * 256ull + (unsigned long long)tid];
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off && s_lb[tid + off] > s_lb[tid]) {
            s_lb[tid] = s_lb[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        arena[best_lb_off + (unsigned long long)row] = s_lb[0];
        reinterpret_cast<unsigned int*>(arena)[cand_count_off + (unsigned long long)row] = 0u;
    }
}

// Filter vocabulary rows whose upper bound `score + delta >= best_lb` into `cand_idx` up to `cand_stride`.
// Grid: (256, m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_cert_filter(
    float* arena,
    const float* err_norms,
    const float* w_norms,
    unsigned long long n,
    unsigned long long scores_off,
    unsigned long long x_l2_off,
    unsigned long long x_err_off,
    unsigned long long best_lb_off,
    unsigned long long cand_idx_off,
    unsigned long long cand_count_off,
    unsigned long long cand_stride
) {
    unsigned int tid = threadIdx.x;
    unsigned int slice_id = blockIdx.x;
    unsigned int row = blockIdx.y;
    unsigned long long slice = (n + 255ull) >> 8ull;
    unsigned long long start = (unsigned long long)slice_id * slice;
    unsigned long long end = start + slice;
    if (end > n) end = n;

    float best_lb = arena[best_lb_off + (unsigned long long)row];
    float x_l2 = arena[x_l2_off + (unsigned long long)row];
    float x_err = arena[x_err_off + (unsigned long long)row];
    unsigned long long row_base = scores_off + (unsigned long long)row * n;
    unsigned int* cnt_ptr = reinterpret_cast<unsigned int*>(arena) + cand_count_off + (unsigned long long)row;
    unsigned int* dst = reinterpret_cast<unsigned int*>(arena) + cand_idx_off + (unsigned long long)row * cand_stride;

    for (unsigned long long idx = start + (unsigned long long)tid; idx < end; idx += 256ull) {
        float sc = arena[row_base + idx];
        float ub = sc + rlx_lmhead_row_delta(err_norms[idx], w_norms[idx], x_l2, x_err);
        if (ub >= best_lb) {
            unsigned int pos = atomicAdd(cnt_ptr, 1u);
            if ((unsigned long long)pos < cand_stride) {
                dst[pos] = (unsigned int)idx;
            }
        }
    }
}

// Certified Q6_K verification: verifies only `cand_idx[0..cnt]` when `1 <= cnt <= cand_stride`,
// or falls back to a full exact Q6_K sweep across all `0..n` rows inside the same graph capture.
// Grid: (16, m, 1), Block: (256, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_q6_k_verify_cert(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long cand_idx_off,
    unsigned long long cand_count_off,
    unsigned long long cand_stride,
    unsigned long long part_val_off,
    unsigned long long part_idx_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int row = blockIdx.y;

    unsigned int h = lane >> 4u;
    unsigned int sl = lane & 15u;
    unsigned int local_x_off = h * 128u + sl * 2u;
    unsigned long long n_sb = k >> 8ull;
    const unsigned short* w_u16_base = reinterpret_cast<const unsigned short*>(arena) + (w_byte_off >> 1ull);
    const unsigned int* cands = reinterpret_cast<const unsigned int*>(arena) + cand_idx_off + (unsigned long long)row * cand_stride;
    unsigned int cnt = reinterpret_cast<const unsigned int*>(arena)[cand_count_off + (unsigned long long)row];
    const float* x_row = arena + x_off + (unsigned long long)row * k;

    float best_v = -3.4028235e38f;
    unsigned int best_j = 0xFFFFFFFFu;
    unsigned long long c_base = (unsigned long long)blockIdx.x * 32ull + (unsigned long long)warp * 4ull;

    if (cnt > 0u && (unsigned long long)cnt <= cand_stride) {
        for (unsigned long long ci = 0ull; ci < 4ull; ++ci) {
            unsigned long long idx_pos = c_base + ci;
            if (idx_pos >= (unsigned long long)cnt) continue;
            unsigned int j = cands[idx_pos];
            if ((unsigned long long)j >= n) continue;

            float sum = rlx_lmhead_q6_k_dot_row(w_u16_base, x_row, n_sb, (unsigned long long)j, lane, h, sl, local_x_off);
            if (lane == 0u) {
                if (best_j == 0xFFFFFFFFu || sum > best_v || (sum == best_v && j < best_j)) {
                    best_v = sum;
                    best_j = j;
                }
            }
        }
    } else {
        for (unsigned long long j_base = c_base; j_base < n; j_base += 512ull) {
            for (unsigned long long ci = 0ull; ci < 4ull; ++ci) {
                unsigned long long j = j_base + ci;
                if (j >= n) continue;

                float sum = rlx_lmhead_q6_k_dot_row(w_u16_base, x_row, n_sb, j, lane, h, sl, local_x_off);
                if (lane == 0u) {
                    unsigned int ju = (unsigned int)j;
                    if (best_j == 0xFFFFFFFFu || sum > best_v || (sum == best_v && ju < best_j)) {
                        best_v = sum;
                        best_j = ju;
                    }
                }
            }
        }
    }

    __shared__ float s_v[8];
    __shared__ unsigned int s_j[8];
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_j[warp] = best_j;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -3.4028235e38f;
        unsigned int fj = 0xFFFFFFFFu;
        for (unsigned int w = 0u; w < 8u; ++w) {
            unsigned int jw = s_j[w];
            float vw = s_v[w];
            if (jw != 0xFFFFFFFFu && (fj == 0xFFFFFFFFu || vw > fv || (vw == fv && jw < fj))) {
                fv = vw;
                fj = jw;
            }
        }
        arena[part_val_off + (unsigned long long)row * 16ull + (unsigned long long)blockIdx.x] = fv;
        reinterpret_cast<unsigned int*>(arena)[part_idx_off + (unsigned long long)row * 16ull + (unsigned long long)blockIdx.x] = fj;
    }
}

// Final 1-warp reduction across the 16 exact Q6_K block partials per row -> f32-encoded token index.
// Grid: (m, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void dequant_matmul_gguf_lmhead_final_argmax(
    float* arena,
    unsigned long long m,
    unsigned long long num_parts,
    unsigned long long part_val_off,
    unsigned long long part_idx_off,
    unsigned long long out_off
) {
    unsigned int row = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if ((unsigned long long)row >= m) return;

    float fv = -3.4028235e38f;
    unsigned int fj = 0xFFFFFFFFu;
    if ((unsigned long long)lane < num_parts) {
        fv = arena[part_val_off + (unsigned long long)row * num_parts + (unsigned long long)lane];
        fj = reinterpret_cast<const unsigned int*>(arena)[part_idx_off + (unsigned long long)row * num_parts + (unsigned long long)lane];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(RLX_SHFL_ALL_LANES, fv, off, 32);
        unsigned int oj = __shfl_xor_sync(RLX_SHFL_ALL_LANES, fj, off, 32);
        if (oj != 0xFFFFFFFFu && (fj == 0xFFFFFFFFu || ov > fv || (ov == fv && oj < fj))) {
            fv = ov;
            fj = oj;
        }
    }
    if (lane == 0u) {
        arena[out_off + (unsigned long long)row] = (float)(fj == 0xFFFFFFFFu ? 0u : fj);
    }
}
