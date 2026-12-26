// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Wave 43 RDNA3 (gfx11*) & RDNA4 (gfx12*) ROCm GGUF WMMA & direct F16 dequant kernels.
// Supports:
//   0  = Q4_K   (256 elems / 144 B, K % 256 == 0)
//   1  = Q5_K   (256 elems / 176 B, K % 256 == 0)
//   2  = Q6_K   (256 elems / 210 B, K % 256 == 0)
//   7  = IQ4_XS (256 elems / 136 B, K % 256 == 0)
//   11 = NVFP4  (64  elems /  36 B, K %  64 == 0)
//   20 = Q8_0   (32  elems /  34 B, K %  64 == 0)
//
// Build modes (selected by #define GMMA_BUILD_MODE + GMMA_SCHEME from rlx-rocm):
//   0 (default): legacy runtime-dispatched entries (gguf_grouped_plan, gguf_grouped_wmma_f16, gguf_dense_wmma_f16)
//   1: scheme-specialized dense WMMA (BM=64, BN=64, BK=64, 256 th, 18 KiB LDS, swapped (M,N) grid)
//   2: scheme-specialized skinny-N dense WMMA (BM=32, BN=32, BK=64, 128 th, N <= 32)
//   3: scheme-specialized small-M verify WMMA (BM=16, BN=32, BK=64, 128 th, 2 K-warps, m = 4..16)
//   4: scheme-specialized fused dense SwiGLU WMMA (BM=64, BN=64, BK=64, 256 th)
//   5: scheme-specialized grouped MoE WMMA (BM=32, BN=64, BK=64, 256 th, 13.8 KiB LDS)
//   6: scheme-specialized fused grouped MoE SwiGLU WMMA (BM=32, BN=64, BK=64, 256 th, 13.8 KiB LDS)
//   7: scheme-specialized direct GGUF -> F16 dequant (for hipblasGemmEx dense prefill m >= 64)
//   8: parallel grouped plan (separate buffer) + vectorized f32 -> f16 cast

#ifndef GMMA_BUILD_MODE
#define GMMA_BUILD_MODE 0
#endif

#ifndef GMMA_SCHEME
#define GMMA_SCHEME 0
#endif

typedef _Float16 wmma_half2 __attribute__((ext_vector_type(2)));
typedef _Float16 wmma_half4 __attribute__((ext_vector_type(4)));
typedef _Float16 wmma_half8 __attribute__((ext_vector_type(8)));
typedef _Float16 wmma_half16 __attribute__((ext_vector_type(16)));
typedef float wmma_float8 __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__)
#define GMMA_NT_LOAD_U32(ptr) __builtin_nontemporal_load((ptr))
#define GMMA_NT_LOAD_U16(ptr) __builtin_nontemporal_load((ptr))
#else
#define GMMA_NT_LOAD_U32(ptr) (*(ptr))
#define GMMA_NT_LOAD_U16(ptr) (*(ptr))
#endif

__device__ __forceinline__ float bits_to_f16_f32(unsigned short bits) {
    union {
        unsigned short u;
        _Float16 h;
    } cvt;
    cvt.u = bits;
    return (float)cvt.h;
}

__device__ __forceinline__ float nvfp4_decode(unsigned int nib) {
    unsigned int mag = nib & 7u;
    unsigned int e = mag >> 1u;
    unsigned int m = mag & 1u;
    unsigned int bits = (e == 0u) ? (m ? 0x3f000000u : 0u) : (((126u + e) << 23u) | (m << 22u));
    bits |= (nib & 8u) << 28u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue4m3_decode(unsigned int b) {
    if (b == 127u) return 0.0f;
    unsigned int u = b & 0x7Fu;
    unsigned int e = u >> 3u;
    unsigned int m = u & 7u;
    if (e == 0u) return (float)m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ int iq4nl_decode(unsigned int nib) {
    unsigned int q = nib >> 2u;
    unsigned int w = (q == 0u) ? 0xBFAD9881u : (q == 1u) ? 0xF6EADDCFu : (q == 2u) ? 0x26190D01u : 0x71594535u;
    return (int)(signed char)((w >> ((nib & 3u) << 3u)) & 0xFFu);
}

__device__ __forceinline__ void gmma_get_scale_min_k4_words(
    unsigned int s0, unsigned int s1, unsigned int s2,
    unsigned int j, unsigned int& sc, unsigned int& mn
) {
    if (j < 4u) {
        unsigned int sh = j * 8u;
        sc = (s0 >> sh) & 63u;
        mn = (s1 >> sh) & 63u;
    } else {
        unsigned int sh = (j - 4u) * 8u;
        unsigned int b_hi = (s2 >> sh) & 0xFFu;
        unsigned int b_s = (s0 >> sh) & 0xFFu;
        unsigned int b_m = (s1 >> sh) & 0xFFu;
        sc = (b_hi & 0x0Fu) | ((b_s >> 6u) << 4u);
        mn = (b_hi >> 4u) | ((b_m >> 6u) << 4u);
    }
}

__device__ __forceinline__ unsigned int gmma_wmma_row(unsigned int parity, int e) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return parity * 8u + (unsigned int)e;
#else
    return parity + (unsigned int)(e * 2);
#endif
}

__device__ __forceinline__ wmma_float8 gmma_wmma_16x16x16(
    const _Float16* a_base,
    unsigned int a_stride,
    const _Float16* b_base,
    unsigned int b_stride,
    unsigned int r16,
    unsigned int parity,
    wmma_float8 acc
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    wmma_half8 a_frag = *reinterpret_cast<const wmma_half8*>(a_base + r16 * a_stride + parity * 8u);
    wmma_half8 b_frag = *reinterpret_cast<const wmma_half8*>(b_base + r16 * b_stride + parity * 8u);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    const _Float16* ar = a_base + r16 * a_stride;
    const _Float16* br = b_base + r16 * b_stride;
    wmma_half8 a0 = *reinterpret_cast<const wmma_half8*>(ar);
    wmma_half8 a1 = *reinterpret_cast<const wmma_half8*>(ar + 8u);
    wmma_half8 b0 = *reinterpret_cast<const wmma_half8*>(br);
    wmma_half8 b1 = *reinterpret_cast<const wmma_half8*>(br + 8u);
    wmma_half16 a_frag = __builtin_shufflevector(
        a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    wmma_half16 b_frag = __builtin_shufflevector(
        b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#else
    (void)a_base; (void)a_stride; (void)b_base; (void)b_stride; (void)r16; (void)parity;
    return acc;
#endif
}

__device__ __forceinline__ float gmma_silu(float x) {
    return x / (1.0f + __expf(-x));
}

#define GMMA_BM 64u
#define GMMA_GROUPED_BM 32u
#define GMMA_BN 64u
#define GMMA_BK 64u
#define GMMA_BK_PAD 72u
#define GMMA_PLAN_MAX_E 512u

template <int SCHEME>
__device__ __forceinline__ unsigned long long gmma_row_bytes(unsigned int K) {
    if constexpr (SCHEME == 0) {
        return (unsigned long long)(K / 256u) * 144ull;
    } else if constexpr (SCHEME == 1) {
        return (unsigned long long)(K / 256u) * 176ull;
    } else if constexpr (SCHEME == 2) {
        return (unsigned long long)(K / 256u) * 210ull;
    } else if constexpr (SCHEME == 7) {
        return (unsigned long long)(K / 256u) * 136ull;
    } else if constexpr (SCHEME == 11) {
        return (unsigned long long)(K / 64u) * 36ull;
    } else {
        return (unsigned long long)(K / 32u) * 34ull;
    }
}

// Cooperatively decode one [BN x 64] weight tile directly from global GGUF bytes into
// FP16 LDS `s_b[BN][72]`. Every weight in the tile is decoded EXACTLY ONCE (zero duplicate
// decode across M-warps or gfx11 half-waves, zero raw s_w staging, zero bank conflicts).
// Uses 8 lanes per weight row -> (N_THREADS / 8) rows per pass.
template <int SCHEME, int BN_ROWS, int N_THREADS, bool USE_NT>
__device__ __forceinline__ void gmma_load_b_f16_tile(
    _Float16 (&s_b)[BN_ROWS][GMMA_BK_PAD],
    const unsigned char* __restrict__ w_bytes,
    unsigned long long e_w_row_base,
    unsigned int n0,
    unsigned int ncols,
    unsigned long long row_b,
    unsigned int kb,
    unsigned int t
) {
    constexpr unsigned int ROWS_PER_PASS = (unsigned int)(N_THREADS / 8);
    constexpr unsigned int PASSES = (unsigned int)BN_ROWS / ROWS_PER_PASS;
    unsigned int r_in = t >> 3u;
    unsigned int l = t & 7u;
    unsigned int l4 = l * 4u;

    #pragma unroll
    for (unsigned int p = 0u; p < PASSES; ++p) {
        unsigned int brow = p * ROWS_PER_PASS + r_in;
        if (brow >= ncols) {
            wmma_half4 z = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            *reinterpret_cast<wmma_half4*>(&s_b[brow][l4]) = z;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][32u + l4]) = z;
            continue;
        }
        unsigned long long row_off = (e_w_row_base + (unsigned long long)(n0 + brow)) * row_b;

        if constexpr (SCHEME == 0) {
            // Q4_K: 144 B / 256 elems (16-byte aligned superblocks)
            unsigned int k_blk = kb >> 2u;
            unsigned int g = kb & 3u;
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)k_blk * 144ull;
            const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(blk);
            unsigned int h0 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 0) : blk32[0];
            unsigned int s0 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 1) : blk32[1];
            unsigned int s1 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 2) : blk32[2];
            unsigned int s2 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 3) : blk32[3];
            float d = bits_to_f16_f32((unsigned short)(h0 & 0xFFFFu));
            float dm = bits_to_f16_f32((unsigned short)(h0 >> 16u));
            unsigned int sc0, mn0, sc1, mn1;
            gmma_get_scale_min_k4_words(s0, s1, s2, g * 2u, sc0, mn0);
            gmma_get_scale_min_k4_words(s0, s1, s2, g * 2u + 1u, sc1, mn1);
            float dl0 = d * (float)sc0;
            float ml0 = dm * (float)mn0;
            float dl1 = d * (float)sc1;
            float ml1 = dm * (float)mn1;
            const unsigned int* qp = blk32 + 4u + g * 8u + l;
            unsigned int qw = USE_NT ? GMMA_NT_LOAD_U32(qp) : *qp;
            wmma_half4 out0, out1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (qw >> (b * 8)) & 0xFFu;
                out0[b] = (_Float16)(fmaf(dl0, (float)(q & 0x0Fu), -ml0));
                out1[b] = (_Float16)(fmaf(dl1, (float)(q >> 4u), -ml1));
            }
            *reinterpret_cast<wmma_half4*>(&s_b[brow][l4]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][32u + l4]) = out1;
        } else if constexpr (SCHEME == 1) {
            // Q5_K: 176 B / 256 elems (16-byte aligned superblocks)
            unsigned int k_blk = kb >> 2u;
            unsigned int g = kb & 3u;
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)k_blk * 176ull;
            const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(blk);
            unsigned int h0 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 0) : blk32[0];
            unsigned int s0 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 1) : blk32[1];
            unsigned int s1 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 2) : blk32[2];
            unsigned int s2 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 3) : blk32[3];
            float d = bits_to_f16_f32((unsigned short)(h0 & 0xFFFFu));
            float dm = bits_to_f16_f32((unsigned short)(h0 >> 16u));
            unsigned int j0 = g * 2u;
            unsigned int j1 = j0 + 1u;
            unsigned int sc0, mn0, sc1, mn1;
            gmma_get_scale_min_k4_words(s0, s1, s2, j0, sc0, mn0);
            gmma_get_scale_min_k4_words(s0, s1, s2, j1, sc1, mn1);
            float dl0 = d * (float)sc0;
            float ml0 = dm * (float)mn0;
            float dl1 = d * (float)sc1;
            float ml1 = dm * (float)mn1;
            unsigned int hbit0 = 1u << j0;
            unsigned int hbit1 = 1u << j1;
            const unsigned int* qhp = blk32 + 4u + l;
            const unsigned int* qp = blk32 + 12u + g * 8u + l;
            unsigned int hw = USE_NT ? GMMA_NT_LOAD_U32(qhp) : *qhp;
            unsigned int qw = USE_NT ? GMMA_NT_LOAD_U32(qp) : *qp;
            wmma_half4 out0, out1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (qw >> (b * 8)) & 0xFFu;
                unsigned int qh = (hw >> (b * 8)) & 0xFFu;
                unsigned int v0 = (q & 0x0Fu) + ((qh & hbit0) ? 16u : 0u);
                unsigned int v1 = (q >> 4u) + ((qh & hbit1) ? 16u : 0u);
                out0[b] = (_Float16)(fmaf(dl0, (float)v0, -ml0));
                out1[b] = (_Float16)(fmaf(dl1, (float)v1, -ml1));
            }
            *reinterpret_cast<wmma_half4*>(&s_b[brow][l4]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][32u + l4]) = out1;
        } else if constexpr (SCHEME == 2) {
            // Q6_K: 210 B / 256 elems (2-byte aligned superblocks)
            unsigned int k_blk = kb >> 2u;
            unsigned int g = kb & 3u;
            unsigned int h = g >> 1u;
            unsigned int hi_half = g & 1u;
            unsigned int qtr0 = hi_half * 2u;
            unsigned int qtr1 = qtr0 + 1u;
            unsigned int is = l >> 2u;
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)k_blk * 210ull;
            const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(blk);
            unsigned short d_bits = USE_NT ? GMMA_NT_LOAD_U16(blk16 + 104u) : blk16[104u];
            float d = bits_to_f16_f32(d_bits);
            float ds0 = d * (float)(signed char)blk[192u + h * 8u + is + qtr0 * 2u];
            float ds1 = d * (float)(signed char)blk[192u + h * 8u + is + qtr1 * 2u];
            unsigned int o_ql0 = h * 32u + l * 2u;
            unsigned int o_ql1 = h * 32u + 16u + l * 2u;
            unsigned int o_qh = 64u + h * 16u + l * 2u;
            unsigned int ql0_w = (unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_ql0) : blk16[o_ql0])
                | ((unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_ql0 + 1u) : blk16[o_ql0 + 1u]) << 16u);
            unsigned int ql1_w = (unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_ql1) : blk16[o_ql1])
                | ((unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_ql1 + 1u) : blk16[o_ql1 + 1u]) << 16u);
            unsigned int qh_w = (unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_qh) : blk16[o_qh])
                | ((unsigned int)(USE_NT ? GMMA_NT_LOAD_U16(blk16 + o_qh + 1u) : blk16[o_qh + 1u]) << 16u);
            unsigned int qh_sh0 = qtr0 * 2u;
            unsigned int qh_sh1 = qtr1 * 2u;
            wmma_half4 out0, out1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int b0 = (ql0_w >> (b * 8)) & 0xFFu;
                unsigned int b1 = (ql1_w >> (b * 8)) & 0xFFu;
                unsigned int bh = (qh_w >> (b * 8)) & 0xFFu;
                unsigned int lo0 = hi_half ? (b0 >> 4u) : (b0 & 0x0Fu);
                unsigned int lo1 = hi_half ? (b1 >> 4u) : (b1 & 0x0Fu);
                int v0 = (int)(lo0 | (((bh >> qh_sh0) & 3u) << 4u)) - 32;
                int v1 = (int)(lo1 | (((bh >> qh_sh1) & 3u) << 4u)) - 32;
                out0[b] = (_Float16)(ds0 * (float)v0);
                out1[b] = (_Float16)(ds1 * (float)v1);
            }
            *reinterpret_cast<wmma_half4*>(&s_b[brow][l4]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][32u + l4]) = out1;
        } else if constexpr (SCHEME == 7) {
            // IQ4_XS: 136 B / 256 elems (8-byte aligned superblocks)
            unsigned int k_blk = kb >> 2u;
            unsigned int g = kb & 3u;
            unsigned int sub_half = l >> 2u;
            unsigned int l_in = (l & 3u) * 4u;
            unsigned int ib = g * 2u + sub_half;
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)k_blk * 136ull;
            const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(blk);
            unsigned int hdr0 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 0) : blk32[0];
            unsigned int hdr1 = USE_NT ? GMMA_NT_LOAD_U32(blk32 + 1) : blk32[1];
            float d = bits_to_f16_f32((unsigned short)(hdr0 & 0xFFFFu));
            unsigned int scales_h = hdr0 >> 16u;
            unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
            unsigned int lo_s = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
            unsigned int hi_s = (scales_h >> (2u * ib)) & 0x03u;
            float dl = d * (float)((int)(lo_s | (hi_s << 4u)) - 32);
            const unsigned int* qp = blk32 + 2u + ib * 4u + (l & 3u);
            unsigned int qw = USE_NT ? GMMA_NT_LOAD_U32(qp) : *qp;
            wmma_half4 out0, out1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (qw >> (b * 8)) & 0xFFu;
                out0[b] = (_Float16)(dl * (float)iq4nl_decode(q & 0x0Fu));
                out1[b] = (_Float16)(dl * (float)iq4nl_decode(q >> 4u));
            }
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sub_half * 32u + l_in]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sub_half * 32u + 16u + l_in]) = out1;
        } else if constexpr (SCHEME == 11) {
            // NVFP4: 36 B / 64 elems (4-byte aligned blocks)
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)kb * 36ull;
            unsigned int sb = l >> 1u;
            unsigned int half_sb = l & 1u;
            float s = ue4m3_decode((unsigned int)blk[sb]);
            const unsigned int* qp = reinterpret_cast<const unsigned int*>(blk + 4u + sb * 8u + half_sb * 4u);
            unsigned int qw = USE_NT ? GMMA_NT_LOAD_U32(qp) : *qp;
            wmma_half4 out0, out1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (qw >> (b * 8)) & 0xFFu;
                out0[b] = (_Float16)(s * nvfp4_decode(q & 0x0Fu));
                out1[b] = (_Float16)(s * nvfp4_decode(q >> 4u));
            }
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sb * 16u + half_sb * 4u]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sb * 16u + 8u + half_sb * 4u]) = out1;
        } else {
            // Q8_0 (SCHEME == 20): 34 B / 32 elems (2-byte aligned), 2 blocks per BK=64
            unsigned int sub_blk = l >> 2u;
            unsigned int l_in = (l & 3u) * 8u;
            const unsigned char* blk = w_bytes + row_off + (unsigned long long)(kb * 2u + sub_blk) * 34ull;
            const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(blk);
            float d = bits_to_f16_f32(USE_NT ? GMMA_NT_LOAD_U16(blk16) : blk16[0]);
            const unsigned short* qp16 = blk16 + 1u + (l_in >> 1u);
            unsigned short w0 = USE_NT ? GMMA_NT_LOAD_U16(qp16 + 0u) : qp16[0];
            unsigned short w1 = USE_NT ? GMMA_NT_LOAD_U16(qp16 + 1u) : qp16[1];
            unsigned short w2 = USE_NT ? GMMA_NT_LOAD_U16(qp16 + 2u) : qp16[2];
            unsigned short w3 = USE_NT ? GMMA_NT_LOAD_U16(qp16 + 3u) : qp16[3];
            wmma_half4 out0 = {
                (_Float16)(d * (float)(signed char)(w0 & 0xFFu)),
                (_Float16)(d * (float)(signed char)(w0 >> 8u)),
                (_Float16)(d * (float)(signed char)(w1 & 0xFFu)),
                (_Float16)(d * (float)(signed char)(w1 >> 8u)),
            };
            wmma_half4 out1 = {
                (_Float16)(d * (float)(signed char)(w2 & 0xFFu)),
                (_Float16)(d * (float)(signed char)(w2 >> 8u)),
                (_Float16)(d * (float)(signed char)(w3 & 0xFFu)),
                (_Float16)(d * (float)(signed char)(w3 >> 8u)),
            };
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sub_blk * 32u + l_in]) = out0;
            *reinterpret_cast<wmma_half4*>(&s_b[brow][sub_blk * 32u + l_in + 4u]) = out1;
        }
    }
}

// Parallel grouped MoE planning (E <= 512, 256 threads).
__device__ __forceinline__ void gmma_grouped_plan_impl(
    const float* __restrict__ arena,
    unsigned long long idx_f32_off,
    unsigned int* __restrict__ sc,
    unsigned int m,
    unsigned int E,
    unsigned int bm,
    unsigned int idx_width,
    unsigned int idx_row_stride
) {
    __shared__ unsigned int s_cnt[GMMA_PLAN_MAX_E];
    __shared__ unsigned int s_warp_c[16];
    __shared__ unsigned int s_warp_t[16];

    unsigned int t = threadIdx.x; // 0..255
    unsigned int warp = t >> 5u;  // 0..7
    unsigned int lane = t & 31u;  // 0..31
    if (E > GMMA_PLAN_MAX_E) return;

    for (unsigned int e = t; e < E; e += 256u) {
        s_cnt[e] = 0u;
    }
    __syncthreads();

    for (unsigned int i = t; i < m; i += 256u) {
        unsigned int ioff = (idx_width == idx_row_stride)
            ? i
            : ((i / idx_width) * idx_row_stride + (i % idx_width));
        float ef = arena[idx_f32_off + (unsigned long long)ioff];
        if (ef >= 0.0f) {
            unsigned int e = (unsigned int)ef;
            if (e < E) {
                atomicAdd(&s_cnt[e], 1u);
            }
        }
    }
    __syncthreads();

    unsigned int c0 = (t < E) ? s_cnt[t] : 0u;
    unsigned int t0 = (c0 + bm - 1u) / bm;
    unsigned int c1 = (t + 256u < E) ? s_cnt[t + 256u] : 0u;
    unsigned int t1 = (c1 + bm - 1u) / bm;

    unsigned int cs0 = c0, ts0 = t0;
    unsigned int cs1 = c1, ts1 = t1;
    #pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1u) {
        unsigned int uc0 = __shfl_up(cs0, off, 32);
        unsigned int ut0 = __shfl_up(ts0, off, 32);
        unsigned int uc1 = __shfl_up(cs1, off, 32);
        unsigned int ut1 = __shfl_up(ts1, off, 32);
        if (lane >= off) {
            cs0 += uc0;
            ts0 += ut0;
            cs1 += uc1;
            ts1 += ut1;
        }
    }
    if (lane == 31u) {
        s_warp_c[warp] = cs0;
        s_warp_t[warp] = ts0;
        s_warp_c[8u + warp] = cs1;
        s_warp_t[8u + warp] = ts1;
    }
    __syncthreads();

    if (warp == 0u && lane < 16u) {
        unsigned int wc = s_warp_c[lane];
        unsigned int wt = s_warp_t[lane];
        #pragma unroll
        for (unsigned int off = 1u; off < 16u; off <<= 1u) {
            unsigned int uwc = __shfl_up(wc, off, 32);
            unsigned int uwt = __shfl_up(wt, off, 32);
            if (lane >= off) {
                wc += uwc;
                wt += uwt;
            }
        }
        s_warp_c[lane] = wc;
        s_warp_t[lane] = wt;
    }
    __syncthreads();

    unsigned int* plan_off = sc + 1u;
    unsigned int* plan_perm = plan_off + (E + 1u);
    unsigned int max_tasks = E + (m + bm - 1u) / bm;
    unsigned int* task_e = plan_perm + m;
    unsigned int* task_base = task_e + max_tasks;

    unsigned int base_c0 = (warp > 0u) ? s_warp_c[warp - 1u] : 0u;
    unsigned int base_t0 = (warp > 0u) ? s_warp_t[warp - 1u] : 0u;
    unsigned int base_c1 = s_warp_c[7u + warp];
    unsigned int base_t1 = s_warp_t[7u + warp];

    if (t < E) {
        unsigned int off = base_c0 + (cs0 - c0);
        unsigned int toff = base_t0 + (ts0 - t0);
        plan_off[t] = off;
        s_cnt[t] = off;
        for (unsigned int tl = 0u; tl < t0; ++tl) {
            unsigned int tk = toff + tl;
            if (tk < max_tasks) {
                task_e[tk] = t;
                task_base[tk] = off + tl * bm;
            }
        }
    }
    if (t + 256u < E) {
        unsigned int e = t + 256u;
        unsigned int off = base_c1 + (cs1 - c1);
        unsigned int toff = base_t1 + (ts1 - t1);
        plan_off[e] = off;
        s_cnt[e] = off;
        for (unsigned int tl = 0u; tl < t1; ++tl) {
            unsigned int tk = toff + tl;
            if (tk < max_tasks) {
                task_e[tk] = e;
                task_base[tk] = off + tl * bm;
            }
        }
    }
    if (t == 0u) {
        plan_off[E] = s_warp_c[15];
        sc[0] = s_warp_t[15];
    }
    __syncthreads();

    for (unsigned int i = t; i < m; i += 256u) {
        unsigned int ioff = (idx_width == idx_row_stride)
            ? i
            : ((i / idx_width) * idx_row_stride + (i % idx_width));
        float ef = arena[idx_f32_off + (unsigned long long)ioff];
        if (ef >= 0.0f) {
            unsigned int e = (unsigned int)ef;
            if (e < E) {
                unsigned int slot = atomicAdd(&s_cnt[e], 1u);
                plan_perm[slot] = i;
            }
        }
    }
}

// Core cooperative-LDS WMMA GEMM tile runner.
// Supported geometries:
//   Dense standard: BM=64, BN=64, N_THREADS=256 (2 M-warps x 4 N-warps, MT=2, 18 KiB LDS)
//   Dense skinny-N: BM=32, BN=32, N_THREADS=128 (2 M-warps x 2 N-warps, MT=1,  9 KiB LDS)
//   Grouped MoE:    BM=32, BN=64, N_THREADS=256 (2 M-warps x 4 N-warps, MT=1, 13.8 KiB LDS)
template <int SCHEME, int BM_ROWS, int BN_COLS, int N_THREADS, bool IS_GROUPED, bool USE_NT_W>
__device__ __forceinline__ void gguf_wmma_tile_coop(
    float* __restrict__ arena,
    unsigned long long x_f32_off,
    const unsigned char* __restrict__ w_bytes,
    unsigned long long e_w_row_base,
    unsigned long long out_f32_off,
    const unsigned int* __restrict__ plan_perm,
    unsigned int base,
    unsigned int end,
    unsigned int n0,
    unsigned int K,
    unsigned int N,
    unsigned int x_row_div
) {
#if defined(__gfx1200__) || defined(__gfx1201__) \
    || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    constexpr int N_N_WARPS = BN_COLS / 16;
    constexpr int N_M_WARPS = (N_THREADS / 32) / N_N_WARPS;
    constexpr int MT = BM_ROWS / (N_M_WARPS * 16);
    constexpr int A_ITERS = (BM_ROWS * 16) / N_THREADS; // 64 elems/row / 4 = 16 float4s/row

    __shared__ __attribute__((aligned(16))) _Float16 s_a[BM_ROWS][GMMA_BK_PAD];
    __shared__ __attribute__((aligned(16))) _Float16 s_b[BN_COLS][GMMA_BK_PAD];
    __shared__ unsigned int s_pair[IS_GROUPED ? BM_ROWS : 1];
    __shared__ unsigned int s_xrow[IS_GROUPED ? BM_ROWS : 1];

    unsigned int t = threadIdx.x;
    unsigned int warp = t >> 5u;
    unsigned int lane = t & 31u;
    unsigned int mw = warp / (unsigned int)N_N_WARPS;
    unsigned int nw = warp - mw * (unsigned int)N_N_WARPS;
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    if constexpr (IS_GROUPED) {
        if (t < (unsigned int)BM_ROWS) {
            unsigned int slot = base + t;
            if (slot < end) {
                unsigned int pair = plan_perm[slot];
                s_pair[t] = pair;
                s_xrow[t] = (x_row_div > 1u) ? (pair / x_row_div) : pair;
            } else {
                s_pair[t] = 0u;
                s_xrow[t] = 0u;
            }
        }
        __syncthreads();
    }

    unsigned long long row_b = gmma_row_bytes<SCHEME>(K);
    wmma_float8 acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt] = wmma_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    unsigned int ncols = N - n0;
    unsigned int ksteps = K / GMMA_BK;
    unsigned int m_rows_tile = end - base;
    if (m_rows_tile > (unsigned int)BM_ROWS) m_rows_tile = (unsigned int)BM_ROWS;
    bool m_active = (mw * (unsigned int)(MT * 16)) < m_rows_tile;
    bool x_aligned = ((x_f32_off & 3ull) == 0ull);
    unsigned int bn_base = nw * 16u;

    for (unsigned int kb = 0u; kb < ksteps; ++kb) {
        gmma_load_b_f16_tile<SCHEME, BN_COLS, N_THREADS, USE_NT_W>(
            s_b, w_bytes, e_w_row_base, n0, ncols, row_b, kb, t
        );

        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            unsigned int idx = t + (unsigned int)(j * N_THREADS);
            unsigned int arow = idx >> 4u;
            unsigned int chunk = idx & 15u;
            wmma_half4 ah = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            if (arow < m_rows_tile) {
                unsigned int xrow = IS_GROUPED ? s_xrow[arow] : (base + arow);
                const float* xp = arena + x_f32_off
                    + (unsigned long long)xrow * (unsigned long long)K
                    + (unsigned long long)kb * 64ull
                    + (unsigned long long)(chunk * 4u);
                if (x_aligned) {
                    float4 xv = *reinterpret_cast<const float4*>(xp);
                    ah = wmma_half4{(_Float16)xv.x, (_Float16)xv.y, (_Float16)xv.z, (_Float16)xv.w};
                } else {
                    ah = wmma_half4{(_Float16)xp[0], (_Float16)xp[1], (_Float16)xp[2], (_Float16)xp[3]};
                }
            }
            *reinterpret_cast<wmma_half4*>(&s_a[arow][chunk * 4u]) = ah;
        }
        __syncthreads();

        if (m_active) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < GMMA_BK; kk += 16u) {
                const _Float16* b_ptr = &s_b[bn_base][kk];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const _Float16* a_ptr =
                        &s_a[mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u][kk];
                    acc[mt] = gmma_wmma_16x16x16(
                        a_ptr, GMMA_BK_PAD, b_ptr, GMMA_BK_PAD, r16, parity, acc[mt]
                    );
                }
            }
        }
        __syncthreads();
    }

    if (!m_active) return;
    unsigned int cn = n0 + bn_base + r16;
    if (cn >= N) return;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int local_m = mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + gmma_wmma_row(parity, e);
            if (local_m < m_rows_tile) {
                unsigned int pair = IS_GROUPED ? s_pair[local_m] : (base + local_m);
                arena[out_f32_off + (unsigned long long)pair * (unsigned long long)N + (unsigned long long)cn] =
                    acc[mt][e];
            }
        }
    }
#endif
}

// Fused gate + up + SwiGLU cooperative-LDS WMMA tile runner.
// Loads X (`s_a`) ONCE per K-step, reuses `s_b` for W_gate then W_up.
template <int SCHEME, int BM_ROWS, int BN_COLS, int N_THREADS, bool IS_GROUPED, bool USE_NT_W>
__device__ __forceinline__ void gguf_wmma_swiglu_tile_coop(
    float* __restrict__ arena,
    unsigned long long x_f32_off,
    const unsigned char* __restrict__ wg_bytes,
    const unsigned char* __restrict__ wu_bytes,
    unsigned long long e_w_row_base,
    unsigned long long out_f32_off,
    const unsigned int* __restrict__ plan_perm,
    unsigned int base,
    unsigned int end,
    unsigned int n0,
    unsigned int K,
    unsigned int N,
    unsigned int x_row_div
) {
#if defined(__gfx1200__) || defined(__gfx1201__) \
    || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    constexpr int N_N_WARPS = BN_COLS / 16;
    constexpr int N_M_WARPS = (N_THREADS / 32) / N_N_WARPS;
    constexpr int MT = BM_ROWS / (N_M_WARPS * 16);
    constexpr int A_ITERS = (BM_ROWS * 16) / N_THREADS;

    __shared__ __attribute__((aligned(16))) _Float16 s_a[BM_ROWS][GMMA_BK_PAD];
    __shared__ __attribute__((aligned(16))) _Float16 s_b[BN_COLS][GMMA_BK_PAD];
    __shared__ unsigned int s_pair[IS_GROUPED ? BM_ROWS : 1];
    __shared__ unsigned int s_xrow[IS_GROUPED ? BM_ROWS : 1];

    unsigned int t = threadIdx.x;
    unsigned int warp = t >> 5u;
    unsigned int lane = t & 31u;
    unsigned int mw = warp / (unsigned int)N_N_WARPS;
    unsigned int nw = warp - mw * (unsigned int)N_N_WARPS;
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    if constexpr (IS_GROUPED) {
        if (t < (unsigned int)BM_ROWS) {
            unsigned int slot = base + t;
            if (slot < end) {
                unsigned int pair = plan_perm[slot];
                s_pair[t] = pair;
                s_xrow[t] = (x_row_div > 1u) ? (pair / x_row_div) : pair;
            } else {
                s_pair[t] = 0u;
                s_xrow[t] = 0u;
            }
        }
        __syncthreads();
    }

    unsigned long long row_b = gmma_row_bytes<SCHEME>(K);
    wmma_float8 acc_g[MT];
    wmma_float8 acc_u[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc_g[mt] = wmma_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[mt] = wmma_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    unsigned int ncols = N - n0;
    unsigned int ksteps = K / GMMA_BK;
    unsigned int m_rows_tile = end - base;
    if (m_rows_tile > (unsigned int)BM_ROWS) m_rows_tile = (unsigned int)BM_ROWS;
    bool m_active = (mw * (unsigned int)(MT * 16)) < m_rows_tile;
    bool x_aligned = ((x_f32_off & 3ull) == 0ull);
    unsigned int bn_base = nw * 16u;

    for (unsigned int kb = 0u; kb < ksteps; ++kb) {
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            unsigned int idx = t + (unsigned int)(j * N_THREADS);
            unsigned int arow = idx >> 4u;
            unsigned int chunk = idx & 15u;
            wmma_half4 ah = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            if (arow < m_rows_tile) {
                unsigned int xrow = IS_GROUPED ? s_xrow[arow] : (base + arow);
                const float* xp = arena + x_f32_off
                    + (unsigned long long)xrow * (unsigned long long)K
                    + (unsigned long long)kb * 64ull
                    + (unsigned long long)(chunk * 4u);
                if (x_aligned) {
                    float4 xv = *reinterpret_cast<const float4*>(xp);
                    ah = wmma_half4{(_Float16)xv.x, (_Float16)xv.y, (_Float16)xv.z, (_Float16)xv.w};
                } else {
                    ah = wmma_half4{(_Float16)xp[0], (_Float16)xp[1], (_Float16)xp[2], (_Float16)xp[3]};
                }
            }
            *reinterpret_cast<wmma_half4*>(&s_a[arow][chunk * 4u]) = ah;
        }
        gmma_load_b_f16_tile<SCHEME, BN_COLS, N_THREADS, USE_NT_W>(
            s_b, wg_bytes, e_w_row_base, n0, ncols, row_b, kb, t
        );
        __syncthreads();

        if (m_active) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < GMMA_BK; kk += 16u) {
                const _Float16* b_ptr = &s_b[bn_base][kk];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const _Float16* a_ptr =
                        &s_a[mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u][kk];
                    acc_g[mt] = gmma_wmma_16x16x16(
                        a_ptr, GMMA_BK_PAD, b_ptr, GMMA_BK_PAD, r16, parity, acc_g[mt]
                    );
                }
            }
        }
        __syncthreads();

        gmma_load_b_f16_tile<SCHEME, BN_COLS, N_THREADS, USE_NT_W>(
            s_b, wu_bytes, e_w_row_base, n0, ncols, row_b, kb, t
        );
        __syncthreads();

        if (m_active) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < GMMA_BK; kk += 16u) {
                const _Float16* b_ptr = &s_b[bn_base][kk];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const _Float16* a_ptr =
                        &s_a[mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u][kk];
                    acc_u[mt] = gmma_wmma_16x16x16(
                        a_ptr, GMMA_BK_PAD, b_ptr, GMMA_BK_PAD, r16, parity, acc_u[mt]
                    );
                }
            }
        }
        __syncthreads();
    }

    if (!m_active) return;
    unsigned int cn = n0 + bn_base + r16;
    if (cn >= N) return;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int local_m = mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + gmma_wmma_row(parity, e);
            if (local_m < m_rows_tile) {
                unsigned int pair = IS_GROUPED ? s_pair[local_m] : (base + local_m);
                arena[out_f32_off + (unsigned long long)pair * (unsigned long long)N + (unsigned long long)cn] =
                    gmma_silu(acc_g[mt][e]) * acc_u[mt][e];
            }
        }
    }
#endif
}

// Small-M DFlash2 verify WMMA (m = 4..16, BM=16, BN=32, BK=64, 128 threads = 2 N-warps x 2 K-warps).
// Splits K across 2 K-warps inside each block and reduces in 2 KiB LDS (zero extra arena scratch).
template <int SCHEME>
__device__ __forceinline__ void gguf_verify_wmma_impl(
    float* __restrict__ arena,
    unsigned long long x_f32_off,
    const unsigned char* __restrict__ w_bytes,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N
) {
#if defined(__gfx1200__) || defined(__gfx1201__) \
    || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    unsigned int n0 = blockIdx.x * 32u;
    if (n0 >= N || M == 0u || M > 16u) return;

    __shared__ __attribute__((aligned(16))) _Float16 s_a[16][GMMA_BK_PAD];
    __shared__ __attribute__((aligned(16))) _Float16 s_b[32][GMMA_BK_PAD];
    __shared__ float s_red[16][32];

    unsigned int t = threadIdx.x; // 0..127
    unsigned int warp = t >> 5u;  // 0..3
    unsigned int lane = t & 31u;
    unsigned int kw = warp >> 1u; // 0..1 (K-split: 0 -> kk 0,16; 1 -> kk 32,48)
    unsigned int nw = warp & 1u;  // 0..1 (N-tile: 0 -> 0..15; 1 -> 16..31)
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    unsigned long long row_b = gmma_row_bytes<SCHEME>(K);
    wmma_float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int ncols = N - n0;
    unsigned int ksteps = K / GMMA_BK;
    bool x_aligned = ((x_f32_off & 3ull) == 0ull);
    unsigned int bn_base = nw * 16u;

    for (unsigned int kb = 0u; kb < ksteps; ++kb) {
        gmma_load_b_f16_tile<SCHEME, 32, 128, true>(s_b, w_bytes, 0ull, n0, ncols, row_b, kb, t);
        // 16 rows * 16 float4s = 256 float4s / 128 threads = 2 iters
        #pragma unroll
        for (unsigned int j = 0u; j < 2u; ++j) {
            unsigned int idx = t + j * 128u;
            unsigned int arow = idx >> 4u;
            unsigned int chunk = idx & 15u;
            wmma_half4 ah = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            if (arow < M) {
                const float* xp = arena + x_f32_off
                    + (unsigned long long)arow * (unsigned long long)K
                    + (unsigned long long)kb * 64ull
                    + (unsigned long long)(chunk * 4u);
                if (x_aligned) {
                    float4 xv = *reinterpret_cast<const float4*>(xp);
                    ah = wmma_half4{(_Float16)xv.x, (_Float16)xv.y, (_Float16)xv.z, (_Float16)xv.w};
                } else {
                    ah = wmma_half4{(_Float16)xp[0], (_Float16)xp[1], (_Float16)xp[2], (_Float16)xp[3]};
                }
            }
            *reinterpret_cast<wmma_half4*>(&s_a[arow][chunk * 4u]) = ah;
        }
        __syncthreads();

        unsigned int kk0 = kw * 32u;
        #pragma unroll
        for (unsigned int kk = 0u; kk < 32u; kk += 16u) {
            acc = gmma_wmma_16x16x16(
                &s_a[0][kk0 + kk], GMMA_BK_PAD,
                &s_b[bn_base][kk0 + kk], GMMA_BK_PAD,
                r16, parity, acc
            );
        }
        __syncthreads();
    }

    if (kw == 1u) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int row = gmma_wmma_row(parity, e);
            s_red[row][bn_base + r16] = acc[e];
        }
    }
    __syncthreads();

    if (kw == 0u) {
        unsigned int cn = n0 + bn_base + r16;
        if (cn < N) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int row = gmma_wmma_row(parity, e);
                if (row < M) {
                    arena[out_f32_off + (unsigned long long)row * (unsigned long long)N + (unsigned long long)cn] =
                        acc[e] + s_red[row][bn_base + r16];
                }
            }
        }
    }
#endif
}

// Direct packed GGUF -> FP16 [n, k] dequantization for hipblasGemmEx dense prefill.
// 1 warp (32 lanes) per 256 elements -> 8 warps/block = 2048 elements/block.
template <int SCHEME>
__device__ __forceinline__ void dequant_gguf_to_f16_impl(
    float* __restrict__ arena,
    unsigned long long w_byte_off,
    unsigned long long dst_f16_byte_off,
    unsigned int num_blocks
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    _Float16* dst = reinterpret_cast<_Float16*>(
        reinterpret_cast<unsigned char*>(arena) + dst_f16_byte_off
    );

    if constexpr (SCHEME == 0) {
        // Q4_K: 1 warp per superblock (256 elems, 144 B)
        unsigned int sb = blockIdx.x * 8u + warp;
        if (sb >= num_blocks) return;
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(
            w_bytes + (unsigned long long)sb * 144ull
        );
        unsigned int hdr_word = (lane < 4u) ? GMMA_NT_LOAD_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_word, 0, 32);
        unsigned int s0 = __shfl(hdr_word, 1, 32);
        unsigned int s1 = __shfl(hdr_word, 2, 32);
        unsigned int s2 = __shfl(hdr_word, 3, 32);
        float d = bits_to_f16_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = bits_to_f16_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int l4 = (lane & 7u) * 4u;
        unsigned int sc0, mn0, sc1, mn1;
        gmma_get_scale_min_k4_words(s0, s1, s2, g * 2u, sc0, mn0);
        gmma_get_scale_min_k4_words(s0, s1, s2, g * 2u + 1u, sc1, mn1);
        float dl0 = d * (float)sc0;
        float ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1;
        float ml1 = dm * (float)mn1;
        unsigned int qw = GMMA_NT_LOAD_U32(blk32 + 4u + lane);
        wmma_half4 out0, out1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            out0[b] = (_Float16)(fmaf(dl0, (float)(q & 0x0Fu), -ml0));
            out1[b] = (_Float16)(fmaf(dl1, (float)(q >> 4u), -ml1));
        }
        _Float16* out_sb = dst + (unsigned long long)sb * 256ull;
        *reinterpret_cast<wmma_half4*>(out_sb + g * 64u + l4) = out0;
        *reinterpret_cast<wmma_half4*>(out_sb + g * 64u + 32u + l4) = out1;
    } else if constexpr (SCHEME == 1) {
        // Q5_K: 1 warp per superblock (256 elems, 176 B)
        unsigned int sb = blockIdx.x * 8u + warp;
        if (sb >= num_blocks) return;
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(
            w_bytes + (unsigned long long)sb * 176ull
        );
        unsigned int hdr_word = (lane < 4u) ? GMMA_NT_LOAD_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_word, 0, 32);
        unsigned int s0 = __shfl(hdr_word, 1, 32);
        unsigned int s1 = __shfl(hdr_word, 2, 32);
        unsigned int s2 = __shfl(hdr_word, 3, 32);
        float d = bits_to_f16_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = bits_to_f16_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int l = lane & 7u;
        unsigned int l4 = l * 4u;
        unsigned int j0 = g * 2u;
        unsigned int j1 = j0 + 1u;
        unsigned int sc0, mn0, sc1, mn1;
        gmma_get_scale_min_k4_words(s0, s1, s2, j0, sc0, mn0);
        gmma_get_scale_min_k4_words(s0, s1, s2, j1, sc1, mn1);
        float dl0 = d * (float)sc0;
        float ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1;
        float ml1 = dm * (float)mn1;
        unsigned int hbit0 = 1u << j0;
        unsigned int hbit1 = 1u << j1;
        unsigned int hw = GMMA_NT_LOAD_U32(blk32 + 4u + l);
        unsigned int qw = GMMA_NT_LOAD_U32(blk32 + 12u + lane);
        wmma_half4 out0, out1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            unsigned int qh = (hw >> (b * 8)) & 0xFFu;
            unsigned int v0 = (q & 0x0Fu) + ((qh & hbit0) ? 16u : 0u);
            unsigned int v1 = (q >> 4u) + ((qh & hbit1) ? 16u : 0u);
            out0[b] = (_Float16)(fmaf(dl0, (float)v0, -ml0));
            out1[b] = (_Float16)(fmaf(dl1, (float)v1, -ml1));
        }
        _Float16* out_sb = dst + (unsigned long long)sb * 256ull;
        *reinterpret_cast<wmma_half4*>(out_sb + g * 64u + l4) = out0;
        *reinterpret_cast<wmma_half4*>(out_sb + g * 64u + 32u + l4) = out1;
    } else if constexpr (SCHEME == 2) {
        // Q6_K: 1 warp per superblock (256 elems, 210 B, 2-byte aligned)
        unsigned int sb = blockIdx.x * 8u + warp;
        if (sb >= num_blocks) return;
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(
            w_bytes + (unsigned long long)sb * 210ull
        );
        unsigned int sc_d = (lane < 9u) ? (unsigned int)GMMA_NT_LOAD_U16(blk16 + 96u + lane) : 0u;
        unsigned int d_bits = __shfl(sc_d, 8, 32);
        float d = bits_to_f16_f32((unsigned short)d_bits);
        unsigned int h = lane >> 4u;
        unsigned int sl = lane & 15u;
        unsigned int s01 = __shfl(sc_d, (int)(h * 4u + 0u), 32);
        unsigned int s23 = __shfl(sc_d, (int)(h * 4u + 1u), 32);
        unsigned int s45 = __shfl(sc_d, (int)(h * 4u + 2u), 32);
        unsigned int s67 = __shfl(sc_d, (int)(h * 4u + 3u), 32);
        unsigned int sh_sc = (sl >> 3u) * 8u;
        float ds0 = d * (float)(signed char)((s01 >> sh_sc) & 0xFFu);
        float ds1 = d * (float)(signed char)((s23 >> sh_sc) & 0xFFu);
        float ds2 = d * (float)(signed char)((s45 >> sh_sc) & 0xFFu);
        float ds3 = d * (float)(signed char)((s67 >> sh_sc) & 0xFFu);
        unsigned int ql0_u16 = (unsigned int)GMMA_NT_LOAD_U16(blk16 + h * 32u + sl);
        unsigned int ql1_u16 = (unsigned int)GMMA_NT_LOAD_U16(blk16 + h * 32u + 16u + sl);
        unsigned int qh_u16  = (unsigned int)GMMA_NT_LOAD_U16(blk16 + 64u + h * 16u + sl);
        unsigned int lo0a = ql0_u16 & 0xFFu, lo0b = ql0_u16 >> 8u;
        unsigned int lo1a = ql1_u16 & 0xFFu, lo1b = ql1_u16 >> 8u;
        unsigned int qha  = qh_u16 & 0xFFu,  qhb  = qh_u16 >> 8u;
        _Float16* out_h = dst + (unsigned long long)sb * 256ull + h * 128u + sl * 2u;
        *reinterpret_cast<wmma_half2*>(out_h + 0u) = wmma_half2{
            (_Float16)(ds0 * (float)((int)((lo0a & 0x0Fu) | ((qha & 3u) << 4u)) - 32)),
            (_Float16)(ds0 * (float)((int)((lo0b & 0x0Fu) | ((qhb & 3u) << 4u)) - 32)),
        };
        *reinterpret_cast<wmma_half2*>(out_h + 32u) = wmma_half2{
            (_Float16)(ds1 * (float)((int)((lo1a & 0x0Fu) | (((qha >> 2u) & 3u) << 4u)) - 32)),
            (_Float16)(ds1 * (float)((int)((lo1b & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32)),
        };
        *reinterpret_cast<wmma_half2*>(out_h + 64u) = wmma_half2{
            (_Float16)(ds2 * (float)((int)((lo0a >> 4u) | (((qha >> 4u) & 3u) << 4u)) - 32)),
            (_Float16)(ds2 * (float)((int)((lo0b >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32)),
        };
        *reinterpret_cast<wmma_half2*>(out_h + 96u) = wmma_half2{
            (_Float16)(ds3 * (float)((int)((lo1a >> 4u) | (((qha >> 6u) & 3u) << 4u)) - 32)),
            (_Float16)(ds3 * (float)((int)((lo1b >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32)),
        };
    } else if constexpr (SCHEME == 7) {
        // IQ4_XS: 1 warp per superblock (256 elems, 136 B)
        unsigned int sb = blockIdx.x * 8u + warp;
        if (sb >= num_blocks) return;
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(
            w_bytes + (unsigned long long)sb * 136ull
        );
        unsigned int hdr_word = (lane < 2u) ? GMMA_NT_LOAD_U32(blk32 + lane) : 0u;
        unsigned int hdr0 = __shfl(hdr_word, 0, 32);
        unsigned int hdr1 = __shfl(hdr_word, 1, 32);
        float d = bits_to_f16_f32((unsigned short)(hdr0 & 0xFFFFu));
        unsigned int scales_h = hdr0 >> 16u;
        unsigned int ib = lane >> 2u;
        unsigned int l4 = (lane & 3u) * 4u;
        unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
        unsigned int lo_s = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
        unsigned int hi_s = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * (float)((int)(lo_s | (hi_s << 4u)) - 32);
        unsigned int qw = GMMA_NT_LOAD_U32(blk32 + 2u + lane);
        wmma_half4 out0, out1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            out0[b] = (_Float16)(dl * (float)iq4nl_decode(q & 0x0Fu));
            out1[b] = (_Float16)(dl * (float)iq4nl_decode(q >> 4u));
        }
        _Float16* out_sb = dst + (unsigned long long)sb * 256ull;
        *reinterpret_cast<wmma_half4*>(out_sb + ib * 32u + l4) = out0;
        *reinterpret_cast<wmma_half4*>(out_sb + ib * 32u + 16u + l4) = out1;
    } else if constexpr (SCHEME == 11) {
        // NVFP4: 1 warp covers 4 blocks (4 * 64 = 256 elems)
        unsigned int blk_idx = (blockIdx.x * 8u + warp) * 4u + (lane >> 3u);
        if (blk_idx >= num_blocks) return;
        const unsigned char* blk = w_bytes + (unsigned long long)blk_idx * 36ull;
        unsigned int l = lane & 7u;
        unsigned int sb = l >> 1u;
        unsigned int half_sb = l & 1u;
        float s = ue4m3_decode((unsigned int)blk[sb]);
        unsigned int qw = GMMA_NT_LOAD_U32(
            reinterpret_cast<const unsigned int*>(blk + 4u + sb * 8u + half_sb * 4u)
        );
        wmma_half4 out0, out1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            out0[b] = (_Float16)(s * nvfp4_decode(q & 0x0Fu));
            out1[b] = (_Float16)(s * nvfp4_decode(q >> 4u));
        }
        _Float16* out_blk = dst + (unsigned long long)blk_idx * 64ull;
        *reinterpret_cast<wmma_half4*>(out_blk + sb * 16u + half_sb * 4u) = out0;
        *reinterpret_cast<wmma_half4*>(out_blk + sb * 16u + 8u + half_sb * 4u) = out1;
    } else {
        // Q8_0 (SCHEME == 20): 1 warp covers 8 blocks (8 * 32 = 256 elems)
        unsigned int blk_idx = (blockIdx.x * 8u + warp) * 8u + (lane >> 2u);
        if (blk_idx >= num_blocks) return;
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(
            w_bytes + (unsigned long long)blk_idx * 34ull
        );
        unsigned int l8 = (lane & 3u) * 8u;
        float d = bits_to_f16_f32(GMMA_NT_LOAD_U16(blk16));
        const unsigned short* qp16 = blk16 + 1u + (l8 >> 1u);
        unsigned short w0 = GMMA_NT_LOAD_U16(qp16 + 0u);
        unsigned short w1 = GMMA_NT_LOAD_U16(qp16 + 1u);
        unsigned short w2 = GMMA_NT_LOAD_U16(qp16 + 2u);
        unsigned short w3 = GMMA_NT_LOAD_U16(qp16 + 3u);
        wmma_half4 out0 = {
            (_Float16)(d * (float)(signed char)(w0 & 0xFFu)),
            (_Float16)(d * (float)(signed char)(w0 >> 8u)),
            (_Float16)(d * (float)(signed char)(w1 & 0xFFu)),
            (_Float16)(d * (float)(signed char)(w1 >> 8u)),
        };
        wmma_half4 out1 = {
            (_Float16)(d * (float)(signed char)(w2 & 0xFFu)),
            (_Float16)(d * (float)(signed char)(w2 >> 8u)),
            (_Float16)(d * (float)(signed char)(w3 & 0xFFu)),
            (_Float16)(d * (float)(signed char)(w3 >> 8u)),
        };
        _Float16* out_blk = dst + (unsigned long long)blk_idx * 32ull;
        *reinterpret_cast<wmma_half4*>(out_blk + l8) = out0;
        *reinterpret_cast<wmma_half4*>(out_blk + l8 + 4u) = out1;
    }
}

#if GMMA_BUILD_MODE == 0

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_plan(
    float* arena,
    unsigned long long idx_f32_off,
    unsigned long long scratch_u32_off,
    unsigned int m,
    unsigned int E,
    unsigned int bm,
    unsigned int idx_width,
    unsigned int idx_row_stride
) {
    unsigned int* sc = reinterpret_cast<unsigned int*>(arena) + scratch_u32_off;
    gmma_grouped_plan_impl(arena, idx_f32_off, sc, m, E, bm, idx_width, idx_row_stride);
}

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_wmma_f16(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned long long scratch_u32_off,
    unsigned int m,
    unsigned int K,
    unsigned int N,
    unsigned int E,
    unsigned int scheme_id,
    unsigned int nt,
    unsigned int x_row_div
) {
    unsigned int task = blockIdx.x / nt;
    unsigned int ntile = blockIdx.x - task * nt;

    const unsigned int* sc = reinterpret_cast<const unsigned int*>(arena) + scratch_u32_off;
    unsigned int ntask = sc[0];
    if (task >= ntask) return;

    const unsigned int* plan_off = sc + 1u;
    const unsigned int* plan_perm = plan_off + (E + 1u);
    unsigned int max_tasks = E + (m + GMMA_GROUPED_BM - 1u) / GMMA_GROUPED_BM;
    const unsigned int* task_e = plan_perm + m;
    const unsigned int* task_base = task_e + max_tasks;

    unsigned int e = task_e[task];
    unsigned int base = task_base[task];
    unsigned int end = plan_off[e + 1u];
    unsigned int n0 = ntile * GMMA_BN;
    if (n0 >= N) return;

    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    unsigned long long e_w_row_base = (unsigned long long)e * (unsigned long long)N;
    if (scheme_id == 0u) {
        gguf_wmma_tile_coop<0, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    } else if (scheme_id == 1u) {
        gguf_wmma_tile_coop<1, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    } else if (scheme_id == 2u) {
        gguf_wmma_tile_coop<2, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    } else if (scheme_id == 11u) {
        gguf_wmma_tile_coop<11, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    } else if (scheme_id == 20u) {
        gguf_wmma_tile_coop<20, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    } else {
        gguf_wmma_tile_coop<7, 32, 64, 256, true, false>(arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div);
    }
}

extern "C" __global__ void __launch_bounds__(256) gguf_dense_wmma_f16(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    unsigned int scheme_id
) {
    unsigned int base = blockIdx.x * GMMA_BM;
    unsigned int n0 = blockIdx.y * GMMA_BN;
    if (n0 >= N || base >= M) return;
    unsigned int end = base + GMMA_BM;
    if (end > M) end = M;

    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    if (scheme_id == 0u) {
        gguf_wmma_tile_coop<0, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    } else if (scheme_id == 1u) {
        gguf_wmma_tile_coop<1, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    } else if (scheme_id == 2u) {
        gguf_wmma_tile_coop<2, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    } else if (scheme_id == 11u) {
        gguf_wmma_tile_coop<11, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    } else if (scheme_id == 20u) {
        gguf_wmma_tile_coop<20, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    } else {
        gguf_wmma_tile_coop<7, 64, 64, 256, false, false>(arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u);
    }
}

#elif GMMA_BUILD_MODE == 1

extern "C" __global__ void __launch_bounds__(256) gguf_dense_wmma_f16_s(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N
) {
    unsigned int base = blockIdx.x * GMMA_BM;
    unsigned int n0 = blockIdx.y * GMMA_BN;
    if (n0 >= N || base >= M) return;
    unsigned int end = base + GMMA_BM;
    if (end > M) end = M;
    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    gguf_wmma_tile_coop<GMMA_SCHEME, 64, 64, 256, false, false>(
        arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u
    );
}

#elif GMMA_BUILD_MODE == 2

extern "C" __global__ void __launch_bounds__(128) gguf_dense_skinny_wmma_f16_s(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N
) {
    unsigned int base = blockIdx.x * 32u;
    unsigned int n0 = blockIdx.y * 32u;
    if (n0 >= N || base >= M) return;
    unsigned int end = base + 32u;
    if (end > M) end = M;
    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    gguf_wmma_tile_coop<GMMA_SCHEME, 32, 32, 128, false, false>(
        arena, x_f32_off, w_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u
    );
}

#elif GMMA_BUILD_MODE == 3

extern "C" __global__ void __launch_bounds__(128) gguf_verify_wmma_f16_s(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N
) {
    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    gguf_verify_wmma_impl<GMMA_SCHEME>(arena, x_f32_off, w_bytes, out_f32_off, M, K, N);
}

#elif GMMA_BUILD_MODE == 4

extern "C" __global__ void __launch_bounds__(256) gguf_dense_swiglu_wmma_f16_s(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long wg_byte_off,
    unsigned long long wu_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N
) {
    unsigned int base = blockIdx.x * GMMA_BM;
    unsigned int n0 = blockIdx.y * GMMA_BN;
    if (n0 >= N || base >= M) return;
    unsigned int end = base + GMMA_BM;
    if (end > M) end = M;
    const unsigned char* wg_bytes = reinterpret_cast<const unsigned char*>(arena) + wg_byte_off;
    const unsigned char* wu_bytes = reinterpret_cast<const unsigned char*>(arena) + wu_byte_off;
    gguf_wmma_swiglu_tile_coop<GMMA_SCHEME, 64, 64, 256, false, false>(
        arena, x_f32_off, wg_bytes, wu_bytes, 0ull, out_f32_off, nullptr, base, end, n0, K, N, 1u
    );
}

#elif GMMA_BUILD_MODE == 5

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_wmma_f16_s(
    float* arena,
    const unsigned int* plan_buf,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int m,
    unsigned int K,
    unsigned int N,
    unsigned int E,
    unsigned int nt,
    unsigned int x_row_div
) {
    unsigned int task = blockIdx.x / nt;
    unsigned int ntile = blockIdx.x - task * nt;

    unsigned int ntask = plan_buf[0];
    if (task >= ntask) return;

    const unsigned int* plan_off = plan_buf + 1u;
    const unsigned int* plan_perm = plan_off + (E + 1u);
    unsigned int max_tasks = E + (m + GMMA_GROUPED_BM - 1u) / GMMA_GROUPED_BM;
    const unsigned int* task_e = plan_perm + m;
    const unsigned int* task_base = task_e + max_tasks;

    unsigned int e = task_e[task];
    unsigned int base = task_base[task];
    unsigned int end = plan_off[e + 1u];
    unsigned int n0 = ntile * GMMA_BN;
    if (n0 >= N) return;

    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    unsigned long long e_w_row_base = (unsigned long long)e * (unsigned long long)N;
    gguf_wmma_tile_coop<GMMA_SCHEME, 32, 64, 256, true, true>(
        arena, x_f32_off, w_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div
    );
}

#elif GMMA_BUILD_MODE == 6

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_swiglu_wmma_f16_s(
    float* arena,
    const unsigned int* plan_buf,
    unsigned long long x_f32_off,
    unsigned long long wg_byte_off,
    unsigned long long wu_byte_off,
    unsigned long long out_f32_off,
    unsigned int m,
    unsigned int K,
    unsigned int N,
    unsigned int E,
    unsigned int nt,
    unsigned int x_row_div
) {
    unsigned int task = blockIdx.x / nt;
    unsigned int ntile = blockIdx.x - task * nt;

    unsigned int ntask = plan_buf[0];
    if (task >= ntask) return;

    const unsigned int* plan_off = plan_buf + 1u;
    const unsigned int* plan_perm = plan_off + (E + 1u);
    unsigned int max_tasks = E + (m + GMMA_GROUPED_BM - 1u) / GMMA_GROUPED_BM;
    const unsigned int* task_e = plan_perm + m;
    const unsigned int* task_base = task_e + max_tasks;

    unsigned int e = task_e[task];
    unsigned int base = task_base[task];
    unsigned int end = plan_off[e + 1u];
    unsigned int n0 = ntile * GMMA_BN;
    if (n0 >= N) return;

    const unsigned char* wg_bytes = reinterpret_cast<const unsigned char*>(arena) + wg_byte_off;
    const unsigned char* wu_bytes = reinterpret_cast<const unsigned char*>(arena) + wu_byte_off;
    unsigned long long e_w_row_base = (unsigned long long)e * (unsigned long long)N;
    gguf_wmma_swiglu_tile_coop<GMMA_SCHEME, 32, 64, 256, true, true>(
        arena, x_f32_off, wg_bytes, wu_bytes, e_w_row_base, out_f32_off, plan_perm, base, end, n0, K, N, x_row_div
    );
}

#elif GMMA_BUILD_MODE == 7

extern "C" __global__ void __launch_bounds__(256) dequant_gguf_to_f16_s(
    float* arena,
    unsigned long long w_byte_off,
    unsigned long long dst_f16_byte_off,
    unsigned int num_blocks
) {
    dequant_gguf_to_f16_impl<GMMA_SCHEME>(arena, w_byte_off, dst_f16_byte_off, num_blocks);
}

#elif GMMA_BUILD_MODE == 8

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_plan_buf(
    const float* arena,
    unsigned int* plan_buf,
    unsigned long long idx_f32_off,
    unsigned int m,
    unsigned int E,
    unsigned int bm,
    unsigned int idx_width,
    unsigned int idx_row_stride
) {
    gmma_grouped_plan_impl(arena, idx_f32_off, plan_buf, m, E, bm, idx_width, idx_row_stride);
}

extern "C" __global__ void __launch_bounds__(256) gguf_cast_f32_to_f16_vec(
    float* arena,
    unsigned long long src_f32_off,
    unsigned long long dst_f16_byte_off,
    unsigned long long n_elems
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ull + (unsigned long long)threadIdx.x;
    unsigned long long idx4 = idx * 4ull;
    if (idx4 >= n_elems) return;
    const float* src = arena + src_f32_off;
    _Float16* dst = reinterpret_cast<_Float16*>(
        reinterpret_cast<unsigned char*>(arena) + dst_f16_byte_off
    );
    if (idx4 + 4ull <= n_elems && ((src_f32_off & 3ull) == 0ull)) {
        float4 v = *reinterpret_cast<const float4*>(src + idx4);
        *reinterpret_cast<wmma_half4*>(dst + idx4) =
            wmma_half4{(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
    } else {
        for (unsigned long long i = idx4; i < n_elems && i < idx4 + 4ull; ++i) {
            dst[i] = (_Float16)src[i];
        }
    }
}

#endif
