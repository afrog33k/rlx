// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Wave 43 RDNA3 (gfx11*) & RDNA4 (gfx12*) SOTA GGUF Decode & Verify GEMV/MoE kernels.
// Supports all 5 quantized decode schemes:
//   0  = Q4_K   (256 elems / 144 B, K % 256 == 0)
//   1  = Q5_K   (256 elems / 176 B, K % 256 == 0)
//   2  = Q6_K   (256 elems / 210 B, K % 256 == 0)
//   7  = IQ4_XS (256 elems / 136 B, K % 256 == 0)
//   20 = Q8_0   ( 32 elems /  34 B, K %  32 == 0)
//
// Key RDNA3/4 micro-architectural optimizations:
//   - Single-pass coalesced 128-byte non-temporal weight loads (__builtin_nontemporal_load)
//     so cold weights never evict hot activations from L2/MALL, reading every byte ONCE.
//   - Warp-broadcast superblock headers via __shfl (4 lanes load header, 32 lanes consume).
//   - 2 output columns per Wave32 warp (16 columns/CTA): loads X slice ONCE into registers
//     and reuses across 2 independent column weight streams (4 streams for fused SwiGLU!),
//     doubling memory-level parallelism and halving activation bandwidth.
//   - Full-vector LDS caching for K <= 4096 (single barrier for the entire GEMV!).
//
// Build modes (selected by #define DEC_BUILD_MODE + DEC_SCHEME from rlx-rocm):
//   1: dec_dense_m1_s        (m == 1 dense GEMV)
//   2: dec_dense_multi_m1_s  (m == 1 multi-projection GEMV, 1..3 projs + optional silu_scale0)
//   3: dec_routed_strided_s  (m == 1..63 routed MoE, contiguous or strided, all 5 schemes)
//   4: dec_routed_swiglu_s   (m == 1..63 fused routed MoE gate+up+SwiGLU, all 5 schemes)
//   5: dec_routed_combine_s  (m == 1 fused routed MoE down_proj + Qwen4MoeCombine, all 5 schemes)
//   6: dec_dense_rows_s      (m == 2..8 dense verify GEMV, all 5 schemes)

#ifndef DEC_BUILD_MODE
#define DEC_BUILD_MODE 1
#endif

#ifndef DEC_SCHEME
#define DEC_SCHEME 0
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define DEC_NT_U32(ptr) __builtin_nontemporal_load((ptr))
#define DEC_NT_U16(ptr) __builtin_nontemporal_load((ptr))
#else
#define DEC_NT_U32(ptr) (*(ptr))
#define DEC_NT_U16(ptr) (*(ptr))
#endif

__device__ __forceinline__ float dec_f16_to_f32(unsigned short bits) {
    union {
        unsigned short u;
        _Float16 h;
    } c;
    c.u = bits;
    return (float)c.h;
}

__device__ __forceinline__ int dec_iq4nl(unsigned int nib) {
    unsigned int q = nib >> 2u;
    unsigned int w = (q == 0u) ? 0xBFAD9881u : (q == 1u) ? 0xF6EADDCFu : (q == 2u) ? 0x26190D01u : 0x71594535u;
    return (int)(signed char)((w >> ((nib & 3u) << 3u)) & 0xFFu);
}

__device__ __forceinline__ void dec_scale_min_k4(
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

__device__ __forceinline__ float dec_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float dec_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ unsigned int dec_strided_idx(
    unsigned int r, unsigned int idx_width, unsigned int idx_row_stride
) {
    if (idx_width == 0u || idx_width == idx_row_stride) return r;
    unsigned int row = r / idx_width;
    unsigned int col = r - row * idx_width;
    return row * idx_row_stride + col;
}

template <int SCHEME>
__device__ __forceinline__ unsigned long long dec_row_bytes(unsigned long long k) {
    if constexpr (SCHEME == 0) {
        return (k >> 8ull) * 144ull;
    } else if constexpr (SCHEME == 1) {
        return (k >> 8ull) * 176ull;
    } else if constexpr (SCHEME == 2) {
        return (k >> 8ull) * 210ull;
    } else if constexpr (SCHEME == 7) {
        return (k >> 8ull) * 136ull;
    } else {
        return (k >> 5ull) * 34ull;
    }
}

__device__ __forceinline__ void dec_load_x_lds(
    const float* __restrict__ x_src,
    float* __restrict__ x_dst,
    unsigned int len,
    unsigned int tid,
    bool aligned4
) {
    if (aligned4 && ((len & 3u) == 0u)) {
        unsigned int len4 = len >> 2u;
        const float4* s4 = reinterpret_cast<const float4*>(x_src);
        float4* d4 = reinterpret_cast<float4*>(x_dst);
        for (unsigned int i = tid; i < len4; i += 256u) {
            d4[i] = s4[i];
        }
    } else {
        for (unsigned int i = tid; i < len; i += 256u) {
            x_dst[i] = x_src[i];
        }
    }
}

// Single-pass 256-element dot product of one packed superblock (or up to 8 Q8_0 blocks)
// against pre-loaded activations `x_chunk` (in LDS, 16-byte aligned).
// Each lane loads its 8 activation floats ONCE into registers, then accumulates against
// 1, 2, or 4 independent weight blocks!
struct DecX8 {
    float4 a;
    float4 b;
    float sum_a;
    float sum_b;
};

template <int SCHEME>
__device__ __forceinline__ DecX8 dec_load_x8_for_lane(
    const float* __restrict__ x_chunk,
    unsigned int lane,
    unsigned int valid_elems
) {
    DecX8 r;
    if constexpr (SCHEME == 0 || SCHEME == 1) {
        unsigned int g = lane >> 3u;
        unsigned int l4 = (lane & 7u) * 4u;
        r.a = *reinterpret_cast<const float4*>(x_chunk + g * 64u + l4);
        r.b = *reinterpret_cast<const float4*>(x_chunk + g * 64u + 32u + l4);
        r.sum_a = (r.a.x + r.a.y) + (r.a.z + r.a.w);
        r.sum_b = (r.b.x + r.b.y) + (r.b.z + r.b.w);
    } else if constexpr (SCHEME == 2) {
        unsigned int h = lane >> 4u;
        unsigned int sl = lane & 15u;
        const float* xh = x_chunk + h * 128u + sl * 2u;
        float2 p0 = *reinterpret_cast<const float2*>(xh + 0u);
        float2 p1 = *reinterpret_cast<const float2*>(xh + 32u);
        float2 p2 = *reinterpret_cast<const float2*>(xh + 64u);
        float2 p3 = *reinterpret_cast<const float2*>(xh + 96u);
        r.a = make_float4(p0.x, p0.y, p1.x, p1.y);
        r.b = make_float4(p2.x, p2.y, p3.x, p3.y);
        r.sum_a = 0.0f;
        r.sum_b = 0.0f;
    } else if constexpr (SCHEME == 7) {
        unsigned int ib = lane >> 2u;
        unsigned int l4 = (lane & 3u) * 4u;
        r.a = *reinterpret_cast<const float4*>(x_chunk + ib * 32u + l4);
        r.b = *reinterpret_cast<const float4*>(x_chunk + ib * 32u + 16u + l4);
        r.sum_a = 0.0f;
        r.sum_b = 0.0f;
    } else {
        // Q8_0: 8 blocks of 32 elems = 256 elems; 4 lanes per 32-elem block (8 elems/lane)
        unsigned int off = (lane >> 2u) * 32u + (lane & 3u) * 8u;
        if (off < valid_elems) {
            r.a = *reinterpret_cast<const float4*>(x_chunk + off);
            r.b = *reinterpret_cast<const float4*>(x_chunk + off + 4u);
        } else {
            r.a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            r.b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        r.sum_a = 0.0f;
        r.sum_b = 0.0f;
    }
    return r;
}

template <int SCHEME>
__device__ __forceinline__ float dec_dot_sb(
    const unsigned char* __restrict__ w_sb,
    const DecX8& xv,
    unsigned int lane,
    unsigned int valid_elems
) {
    if constexpr (SCHEME == 0) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 4u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_w, 0, 32);
        unsigned int s0 = __shfl(hdr_w, 1, 32);
        unsigned int s1 = __shfl(hdr_w, 2, 32);
        unsigned int s2 = __shfl(hdr_w, 3, 32);
        float d = dec_f16_to_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = dec_f16_to_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int sc0, mn0, sc1, mn1;
        dec_scale_min_k4(s0, s1, s2, g * 2u, sc0, mn0);
        dec_scale_min_k4(s0, s1, s2, g * 2u + 1u, sc1, mn1);
        float dl0 = d * (float)sc0;
        float ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1;
        float ml1 = dm * (float)mn1;
        unsigned int qw = DEC_NT_U32(blk32 + 4u + lane);
        unsigned int b0 = qw & 0xFFu;
        unsigned int b1 = (qw >> 8u) & 0xFFu;
        unsigned int b2 = (qw >> 16u) & 0xFFu;
        unsigned int b3 = qw >> 24u;
        float dot0 = fmaf((float)(b0 & 0x0Fu), xv.a.x,
                     fmaf((float)(b1 & 0x0Fu), xv.a.y,
                     fmaf((float)(b2 & 0x0Fu), xv.a.z,
                          (float)(b3 & 0x0Fu) * xv.a.w)));
        float dot1 = fmaf((float)(b0 >> 4u), xv.b.x,
                     fmaf((float)(b1 >> 4u), xv.b.y,
                     fmaf((float)(b2 >> 4u), xv.b.z,
                          (float)(b3 >> 4u) * xv.b.w)));
        return fmaf(dl0, dot0, -ml0 * xv.sum_a) + fmaf(dl1, dot1, -ml1 * xv.sum_b);
    } else if constexpr (SCHEME == 1) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 4u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_w, 0, 32);
        unsigned int s0 = __shfl(hdr_w, 1, 32);
        unsigned int s1 = __shfl(hdr_w, 2, 32);
        unsigned int s2 = __shfl(hdr_w, 3, 32);
        float d = dec_f16_to_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = dec_f16_to_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int l = lane & 7u;
        unsigned int j0 = g * 2u;
        unsigned int j1 = j0 + 1u;
        unsigned int sc0, mn0, sc1, mn1;
        dec_scale_min_k4(s0, s1, s2, j0, sc0, mn0);
        dec_scale_min_k4(s0, s1, s2, j1, sc1, mn1);
        float dl0 = d * (float)sc0;
        float ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1;
        float ml1 = dm * (float)mn1;
        unsigned int hw_src = (lane < 8u) ? DEC_NT_U32(blk32 + 4u + lane) : 0u;
        unsigned int hw = __shfl(hw_src, (int)l, 32);
        unsigned int qw = DEC_NT_U32(blk32 + 12u + lane);
        unsigned int hm0 = ((hw >> j0) & 0x01010101u) << 4u;
        unsigned int hm1 = ((hw >> j1) & 0x01010101u) << 4u;
        unsigned int v_lo = (qw & 0x0F0F0F0Fu) | hm0;
        unsigned int v_hi = ((qw >> 4u) & 0x0F0F0F0Fu) | hm1;
        float dot0 = fmaf((float)(v_lo & 0xFFu), xv.a.x,
                     fmaf((float)((v_lo >> 8u) & 0xFFu), xv.a.y,
                     fmaf((float)((v_lo >> 16u) & 0xFFu), xv.a.z,
                          (float)(v_lo >> 24u) * xv.a.w)));
        float dot1 = fmaf((float)(v_hi & 0xFFu), xv.b.x,
                     fmaf((float)((v_hi >> 8u) & 0xFFu), xv.b.y,
                     fmaf((float)((v_hi >> 16u) & 0xFFu), xv.b.z,
                          (float)(v_hi >> 24u) * xv.b.w)));
        return fmaf(dl0, dot0, -ml0 * xv.sum_a) + fmaf(dl1, dot1, -ml1 * xv.sum_b);
    } else if constexpr (SCHEME == 2) {
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(w_sb);
        unsigned int sc_d = (lane < 9u) ? (unsigned int)DEC_NT_U16(blk16 + 96u + lane) : 0u;
        unsigned int d_bits = __shfl(sc_d, 8, 32);
        float d = dec_f16_to_f32((unsigned short)d_bits);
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
        unsigned int ql0_u16 = (unsigned int)DEC_NT_U16(blk16 + h * 32u + sl);
        unsigned int ql1_u16 = (unsigned int)DEC_NT_U16(blk16 + h * 32u + 16u + sl);
        unsigned int qh_u16  = (unsigned int)DEC_NT_U16(blk16 + 64u + h * 16u + sl);
        unsigned int lo0a = ql0_u16 & 0xFFu, lo0b = ql0_u16 >> 8u;
        unsigned int lo1a = ql1_u16 & 0xFFu, lo1b = ql1_u16 >> 8u;
        unsigned int qha  = qh_u16 & 0xFFu,  qhb  = qh_u16 >> 8u;
        float t0 = ds0 * fmaf((float)((int)((lo0a & 0x0Fu) | ((qha & 3u) << 4u)) - 32), xv.a.x,
                              (float)((int)((lo0b & 0x0Fu) | ((qhb & 3u) << 4u)) - 32) * xv.a.y);
        float t1 = ds1 * fmaf((float)((int)((lo1a & 0x0Fu) | (((qha >> 2u) & 3u) << 4u)) - 32), xv.a.z,
                              (float)((int)((lo1b & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32) * xv.a.w);
        float t2 = ds2 * fmaf((float)((int)((lo0a >> 4u) | (((qha >> 4u) & 3u) << 4u)) - 32), xv.b.x,
                              (float)((int)((lo0b >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32) * xv.b.y);
        float t3 = ds3 * fmaf((float)((int)((lo1a >> 4u) | (((qha >> 6u) & 3u) << 4u)) - 32), xv.b.z,
                              (float)((int)((lo1b >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32) * xv.b.w);
        return (t0 + t1) + (t2 + t3);
    } else if constexpr (SCHEME == 7) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 2u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int hdr0 = __shfl(hdr_w, 0, 32);
        unsigned int hdr1 = __shfl(hdr_w, 1, 32);
        float d = dec_f16_to_f32((unsigned short)(hdr0 & 0xFFFFu));
        unsigned int scales_h = hdr0 >> 16u;
        unsigned int ib = lane >> 2u;
        unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
        unsigned int lo_s = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
        unsigned int hi_s = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * (float)((int)(lo_s | (hi_s << 4u)) - 32);
        unsigned int qw = DEC_NT_U32(blk32 + 2u + lane);
        unsigned int b0 = qw & 0xFFu;
        unsigned int b1 = (qw >> 8u) & 0xFFu;
        unsigned int b2 = (qw >> 16u) & 0xFFu;
        unsigned int b3 = qw >> 24u;
        float dot = fmaf((float)dec_iq4nl(b0 & 0x0Fu), xv.a.x,
                    fmaf((float)dec_iq4nl(b1 & 0x0Fu), xv.a.y,
                    fmaf((float)dec_iq4nl(b2 & 0x0Fu), xv.a.z,
                    fmaf((float)dec_iq4nl(b3 & 0x0Fu), xv.a.w,
                    fmaf((float)dec_iq4nl(b0 >> 4u), xv.b.x,
                    fmaf((float)dec_iq4nl(b1 >> 4u), xv.b.y,
                    fmaf((float)dec_iq4nl(b2 >> 4u), xv.b.z,
                         (float)dec_iq4nl(b3 >> 4u) * xv.b.w)))))));
        return dl * dot;
    } else {
        // Q8_0: 8 blocks of 32 elems (34 B each), 4 lanes per 32-elem block
        unsigned int b_in_8 = lane >> 2u;
        unsigned int l8 = (lane & 3u) * 8u;
        if (b_in_8 * 32u >= valid_elems) return 0.0f;
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(w_sb + b_in_8 * 34u);
        unsigned int d_raw = ((lane & 3u) == 0u) ? (unsigned int)DEC_NT_U16(blk16) : 0u;
        unsigned int d_u16 = __shfl(d_raw, (int)(lane & ~3u), 32);
        float d = dec_f16_to_f32((unsigned short)d_u16);
        const unsigned short* qp16 = blk16 + 1u + (l8 >> 1u);
        unsigned short w0 = DEC_NT_U16(qp16 + 0u);
        unsigned short w1 = DEC_NT_U16(qp16 + 1u);
        unsigned short w2 = DEC_NT_U16(qp16 + 2u);
        unsigned short w3 = DEC_NT_U16(qp16 + 3u);
        float dot = fmaf((float)(signed char)(w0 & 0xFFu), xv.a.x,
                    fmaf((float)(signed char)(w0 >> 8u),   xv.a.y,
                    fmaf((float)(signed char)(w1 & 0xFFu), xv.a.z,
                    fmaf((float)(signed char)(w1 >> 8u),   xv.a.w,
                    fmaf((float)(signed char)(w2 & 0xFFu), xv.b.x,
                    fmaf((float)(signed char)(w2 >> 8u),   xv.b.y,
                    fmaf((float)(signed char)(w3 & 0xFFu), xv.b.z,
                         (float)(signed char)(w3 >> 8u)  * xv.b.w)))))));
        return d * dot;
    }
}

// Helper: unpack 8 weights of one superblock/chunk into registers for multi-row (m=2..8) verify.
template <int SCHEME>
__device__ __forceinline__ void dec_unpack_w8(
    const unsigned char* __restrict__ w_sb,
    unsigned int lane,
    unsigned int valid_elems,
    float w_lo[4],
    float w_hi[4]
) {
    if constexpr (SCHEME == 0) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 4u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_w, 0, 32);
        unsigned int s0 = __shfl(hdr_w, 1, 32);
        unsigned int s1 = __shfl(hdr_w, 2, 32);
        unsigned int s2 = __shfl(hdr_w, 3, 32);
        float d = dec_f16_to_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = dec_f16_to_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int sc0, mn0, sc1, mn1;
        dec_scale_min_k4(s0, s1, s2, g * 2u, sc0, mn0);
        dec_scale_min_k4(s0, s1, s2, g * 2u + 1u, sc1, mn1);
        float dl0 = d * (float)sc0, ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1, ml1 = dm * (float)mn1;
        unsigned int qw = DEC_NT_U32(blk32 + 4u + lane);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            w_lo[b] = fmaf(dl0, (float)(q & 0x0Fu), -ml0);
            w_hi[b] = fmaf(dl1, (float)(q >> 4u), -ml1);
        }
    } else if constexpr (SCHEME == 1) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 4u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int h0 = __shfl(hdr_w, 0, 32);
        unsigned int s0 = __shfl(hdr_w, 1, 32);
        unsigned int s1 = __shfl(hdr_w, 2, 32);
        unsigned int s2 = __shfl(hdr_w, 3, 32);
        float d = dec_f16_to_f32((unsigned short)(h0 & 0xFFFFu));
        float dm = dec_f16_to_f32((unsigned short)(h0 >> 16u));
        unsigned int g = lane >> 3u;
        unsigned int l = lane & 7u;
        unsigned int j0 = g * 2u, j1 = j0 + 1u;
        unsigned int sc0, mn0, sc1, mn1;
        dec_scale_min_k4(s0, s1, s2, j0, sc0, mn0);
        dec_scale_min_k4(s0, s1, s2, j1, sc1, mn1);
        float dl0 = d * (float)sc0, ml0 = dm * (float)mn0;
        float dl1 = d * (float)sc1, ml1 = dm * (float)mn1;
        unsigned int hw_src = (lane < 8u) ? DEC_NT_U32(blk32 + 4u + lane) : 0u;
        unsigned int hw = __shfl(hw_src, (int)l, 32);
        unsigned int qw = DEC_NT_U32(blk32 + 12u + lane);
        unsigned int hm0 = ((hw >> j0) & 0x01010101u) << 4u;
        unsigned int hm1 = ((hw >> j1) & 0x01010101u) << 4u;
        unsigned int v_lo = (qw & 0x0F0F0F0Fu) | hm0;
        unsigned int v_hi = ((qw >> 4u) & 0x0F0F0F0Fu) | hm1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            w_lo[b] = fmaf(dl0, (float)((v_lo >> (b * 8)) & 0xFFu), -ml0);
            w_hi[b] = fmaf(dl1, (float)((v_hi >> (b * 8)) & 0xFFu), -ml1);
        }
    } else if constexpr (SCHEME == 2) {
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(w_sb);
        unsigned int sc_d = (lane < 9u) ? (unsigned int)DEC_NT_U16(blk16 + 96u + lane) : 0u;
        unsigned int d_bits = __shfl(sc_d, 8, 32);
        float d = dec_f16_to_f32((unsigned short)d_bits);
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
        unsigned int ql0_u16 = (unsigned int)DEC_NT_U16(blk16 + h * 32u + sl);
        unsigned int ql1_u16 = (unsigned int)DEC_NT_U16(blk16 + h * 32u + 16u + sl);
        unsigned int qh_u16  = (unsigned int)DEC_NT_U16(blk16 + 64u + h * 16u + sl);
        unsigned int lo0a = ql0_u16 & 0xFFu, lo0b = ql0_u16 >> 8u;
        unsigned int lo1a = ql1_u16 & 0xFFu, lo1b = ql1_u16 >> 8u;
        unsigned int qha  = qh_u16 & 0xFFu,  qhb  = qh_u16 >> 8u;
        w_lo[0] = ds0 * (float)((int)((lo0a & 0x0Fu) | ((qha & 3u) << 4u)) - 32);
        w_lo[1] = ds0 * (float)((int)((lo0b & 0x0Fu) | ((qhb & 3u) << 4u)) - 32);
        w_lo[2] = ds1 * (float)((int)((lo1a & 0x0Fu) | (((qha >> 2u) & 3u) << 4u)) - 32);
        w_lo[3] = ds1 * (float)((int)((lo1b & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32);
        w_hi[0] = ds2 * (float)((int)((lo0a >> 4u) | (((qha >> 4u) & 3u) << 4u)) - 32);
        w_hi[1] = ds2 * (float)((int)((lo0b >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32);
        w_hi[2] = ds3 * (float)((int)((lo1a >> 4u) | (((qha >> 6u) & 3u) << 4u)) - 32);
        w_hi[3] = ds3 * (float)((int)((lo1b >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32);
    } else if constexpr (SCHEME == 7) {
        const unsigned int* blk32 = reinterpret_cast<const unsigned int*>(w_sb);
        unsigned int hdr_w = (lane < 2u) ? DEC_NT_U32(blk32 + lane) : 0u;
        unsigned int hdr0 = __shfl(hdr_w, 0, 32);
        unsigned int hdr1 = __shfl(hdr_w, 1, 32);
        float d = dec_f16_to_f32((unsigned short)(hdr0 & 0xFFFFu));
        unsigned int scales_h = hdr0 >> 16u;
        unsigned int ib = lane >> 2u;
        unsigned int sl_byte = (hdr1 >> (8u * (ib >> 1u))) & 0xFFu;
        unsigned int lo_s = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
        unsigned int hi_s = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * (float)((int)(lo_s | (hi_s << 4u)) - 32);
        unsigned int qw = DEC_NT_U32(blk32 + 2u + lane);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned int q = (qw >> (b * 8)) & 0xFFu;
            w_lo[b] = dl * (float)dec_iq4nl(q & 0x0Fu);
            w_hi[b] = dl * (float)dec_iq4nl(q >> 4u);
        }
    } else {
        unsigned int b_in_8 = lane >> 2u;
        unsigned int l8 = (lane & 3u) * 8u;
        if (b_in_8 * 32u >= valid_elems) {
            w_lo[0] = w_lo[1] = w_lo[2] = w_lo[3] = 0.0f;
            w_hi[0] = w_hi[1] = w_hi[2] = w_hi[3] = 0.0f;
            return;
        }
        const unsigned short* blk16 = reinterpret_cast<const unsigned short*>(w_sb + b_in_8 * 34u);
        unsigned int d_raw = ((lane & 3u) == 0u) ? (unsigned int)DEC_NT_U16(blk16) : 0u;
        unsigned int d_u16 = __shfl(d_raw, (int)(lane & ~3u), 32);
        float d = dec_f16_to_f32((unsigned short)d_u16);
        const unsigned short* qp16 = blk16 + 1u + (l8 >> 1u);
        unsigned short q0 = DEC_NT_U16(qp16 + 0u);
        unsigned short q1 = DEC_NT_U16(qp16 + 1u);
        unsigned short q2 = DEC_NT_U16(qp16 + 2u);
        unsigned short q3 = DEC_NT_U16(qp16 + 3u);
        w_lo[0] = d * (float)(signed char)(q0 & 0xFFu);
        w_lo[1] = d * (float)(signed char)(q0 >> 8u);
        w_lo[2] = d * (float)(signed char)(q1 & 0xFFu);
        w_lo[3] = d * (float)(signed char)(q1 >> 8u);
        w_hi[0] = d * (float)(signed char)(q2 & 0xFFu);
        w_hi[1] = d * (float)(signed char)(q2 >> 8u);
        w_hi[2] = d * (float)(signed char)(q3 & 0xFFu);
        w_hi[3] = d * (float)(signed char)(q3 >> 8u);
    }
}

template <int SCHEME>
__device__ __forceinline__ unsigned long long dec_sb_bytes() {
    if constexpr (SCHEME == 0) return 144ull;
    else if constexpr (SCHEME == 1) return 176ull;
    else if constexpr (SCHEME == 2) return 210ull;
    else if constexpr (SCHEME == 7) return 136ull;
    else return 272ull; // 8 * 34 B (256 elems)
}

#if DEC_BUILD_MODE == 1

// Dense m == 1 GEMV: Grid (ceil(n / 16), 1, 1), Block (256, 1, 1), 2 cols/warp.
extern "C" __global__ void __launch_bounds__(256) dec_dense_m1_s(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    __shared__ __attribute__((aligned(16))) float x_sh[4096];

    const unsigned char* w_base = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* w0 = w_base + j0 * rb;
    const unsigned char* w1 = w_base + j1 * rb;
    bool aligned4 = ((x_off & 3ull) == 0ull);
    const float* x_global = arena + x_off;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    unsigned long long k_u = k;
    for (unsigned long long k0 = 0ull; k0 < k_u; k0 += 4096ull) {
        unsigned int chunk = (unsigned int)((k_u - k0 > 4096ull) ? 4096ull : (k_u - k0));
        dec_load_x_lds(x_global + k0, x_sh, chunk, tid, aligned4 && ((k0 & 3ull) == 0ull));
        __syncthreads();

        if (j1 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
                acc1 += dec_dot_sb<DEC_SCHEME>(w1 + off_b, xv, lane, valid);
            }
        } else if (j0 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
            }
        }
        if (k0 + 4096ull < k_u) __syncthreads();
    }

    if (j0 < n) {
        float s0 = dec_warp_sum32(acc0);
        if (lane == 0u) arena[out_off + j0] = s0;
    }
    if (j1 < n) {
        float s1 = dec_warp_sum32(acc1);
        if (lane == 0u) arena[out_off + j1] = s1;
    }
}

#elif DEC_BUILD_MODE == 2

__device__ __forceinline__ void dec_resolve_multi_col(
    unsigned long long j,
    unsigned long long n0,
    unsigned long long n1,
    unsigned long long rb,
    const unsigned char* arena_u8,
    unsigned long long w0_byte_off,
    unsigned long long w1_byte_off,
    unsigned long long w2_byte_off,
    unsigned long long out0_off,
    unsigned long long out1_off,
    unsigned long long out2_off,
    float silu_scale0,
    const unsigned char*& wp,
    unsigned long long& op,
    float& sc
) {
    if (j < n0) {
        wp = arena_u8 + w0_byte_off + j * rb;
        op = out0_off + j;
        sc = silu_scale0;
    } else if (j < n0 + n1) {
        unsigned long long c = j - n0;
        wp = arena_u8 + w1_byte_off + c * rb;
        op = out1_off + c;
        sc = 0.0f;
    } else {
        unsigned long long c = j - n0 - n1;
        wp = arena_u8 + w2_byte_off + c * rb;
        op = out2_off + c;
        sc = 0.0f;
    }
}

// Dense m == 1 multi-projection GEMV (1..3 projections sharing X, optional silu_scale0 on proj 0).
// Grid (ceil((n0+n1+n2) / 16), 1, 1), Block (256, 1, 1), 2 cols/warp.
extern "C" __global__ void __launch_bounds__(256) dec_dense_multi_m1_s(
    float* arena,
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
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long total_n = n0 + n1 + n2;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* arena_u8 = reinterpret_cast<const unsigned char*>(arena);

    const unsigned char* w0_p = nullptr;
    const unsigned char* w1_p = nullptr;
    unsigned long long o0 = 0ull, o1 = 0ull;
    float sc0 = 0.0f, sc1 = 0.0f;
    if (j0 < total_n) {
        dec_resolve_multi_col(j0, n0, n1, rb, arena_u8, w0_byte_off, w1_byte_off, w2_byte_off, out0_off, out1_off, out2_off, silu_scale0, w0_p, o0, sc0);
    }
    if (j1 < total_n) {
        dec_resolve_multi_col(j1, n0, n1, rb, arena_u8, w0_byte_off, w1_byte_off, w2_byte_off, out0_off, out1_off, out2_off, silu_scale0, w1_p, o1, sc1);
    }

    __shared__ __attribute__((aligned(16))) float x_sh[4096];
    bool aligned4 = ((x_off & 3ull) == 0ull);
    const float* x_global = arena + x_off;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (unsigned long long k0 = 0ull; k0 < k; k0 += 4096ull) {
        unsigned int chunk = (unsigned int)((k - k0 > 4096ull) ? 4096ull : (k - k0));
        dec_load_x_lds(x_global + k0, x_sh, chunk, tid, aligned4 && ((k0 & 3ull) == 0ull));
        __syncthreads();

        if (j1 < total_n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0_p + off_b, xv, lane, valid);
                acc1 += dec_dot_sb<DEC_SCHEME>(w1_p + off_b, xv, lane, valid);
            }
        } else if (j0 < total_n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0_p + off_b, xv, lane, valid);
            }
        }
        if (k0 + 4096ull < k) __syncthreads();
    }

    if (j0 < total_n) {
        float s0 = dec_warp_sum32(acc0);
        if (lane == 0u) {
            if (sc0 != 0.0f) s0 = dec_silu(s0 * sc0);
            arena[o0] = s0;
        }
    }
    if (j1 < total_n) {
        float s1 = dec_warp_sum32(acc1);
        if (lane == 0u) {
            if (sc1 != 0.0f) s1 = dec_silu(s1 * sc1);
            arena[o1] = s1;
        }
    }
}

#elif DEC_BUILD_MODE == 3

// Routed MoE GEMV (m == 1..63, contiguous or strided): Grid (ceil(n / 16), m, 1), Block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dec_routed_strided_s(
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
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    unsigned int idx_pos = dec_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    if (eid >= num_experts) {
        if (lane == 0u) {
            if (j0 < n) arena[out_off + r * n + j0] = 0.0f;
            if (j1 < n) arena[out_off + r * n + j1] = 0.0f;
        }
        return;
    }

    unsigned long long xr = (x_row_div > 1ull) ? (r / x_row_div) : r;
    const float* x_global = arena + x_off + xr * k;
    bool aligned4 = (((x_off + xr * k) & 3ull) == 0ull);

    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* w_exp = reinterpret_cast<const unsigned char*>(arena) + w_byte_off + eid * n * rb;
    const unsigned char* w0 = w_exp + j0 * rb;
    const unsigned char* w1 = w_exp + j1 * rb;

    __shared__ __attribute__((aligned(16))) float x_sh[4096];
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned long long k0 = 0ull; k0 < k; k0 += 4096ull) {
        unsigned int chunk = (unsigned int)((k - k0 > 4096ull) ? 4096ull : (k - k0));
        dec_load_x_lds(x_global + k0, x_sh, chunk, tid, aligned4 && ((k0 & 3ull) == 0ull));
        __syncthreads();

        if (j1 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
                acc1 += dec_dot_sb<DEC_SCHEME>(w1 + off_b, xv, lane, valid);
            }
        } else if (j0 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                acc0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
            }
        }
        if (k0 + 4096ull < k) __syncthreads();
    }

    if (j0 < n) {
        float s0 = dec_warp_sum32(acc0);
        if (lane == 0u) arena[out_off + r * n + j0] = s0;
    }
    if (j1 < n) {
        float s1 = dec_warp_sum32(acc1);
        if (lane == 0u) arena[out_off + r * n + j1] = s1;
    }
}

#elif DEC_BUILD_MODE == 4

// Fused Routed MoE Gate + Up + SwiGLU (m == 1..63, all 5 schemes).
// Grid (ceil(n / 16), m, 1), Block (256, 1, 1), 2 cols/warp (4x X register reuse!).
extern "C" __global__ void __launch_bounds__(256) dec_routed_swiglu_s(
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
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    unsigned int idx_pos = dec_strided_idx((unsigned int)r, (unsigned int)idx_width, (unsigned int)idx_row_stride);
    float ef = arena[idx_off + (unsigned long long)idx_pos];
    unsigned long long eid = (ef >= 0.0f) ? (unsigned long long)(unsigned int)ef : num_experts;
    if (eid >= num_experts) {
        if (lane == 0u) {
            if (j0 < n) arena[out_off + r * n + j0] = 0.0f;
            if (j1 < n) arena[out_off + r * n + j1] = 0.0f;
        }
        return;
    }

    unsigned long long xr = (x_row_div > 1ull) ? (r / x_row_div) : r;
    const float* x_global = arena + x_off + xr * k;
    bool aligned4 = (((x_off + xr * k) & 3ull) == 0ull);

    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* arena_u8 = reinterpret_cast<const unsigned char*>(arena);
    const unsigned char* wg_exp = arena_u8 + w_gate_byte_off + eid * n * rb;
    const unsigned char* wu_exp = arena_u8 + w_up_byte_off + eid * n * rb;
    const unsigned char* wg0 = wg_exp + j0 * rb;
    const unsigned char* wu0 = wu_exp + j0 * rb;
    const unsigned char* wg1 = wg_exp + j1 * rb;
    const unsigned char* wu1 = wu_exp + j1 * rb;

    __shared__ __attribute__((aligned(16))) float x_sh[4096];
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (unsigned long long k0 = 0ull; k0 < k; k0 += 4096ull) {
        unsigned int chunk = (unsigned int)((k - k0 > 4096ull) ? 4096ull : (k - k0));
        dec_load_x_lds(x_global + k0, x_sh, chunk, tid, aligned4 && ((k0 & 3ull) == 0ull));
        __syncthreads();

        if (j1 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                g0 += dec_dot_sb<DEC_SCHEME>(wg0 + off_b, xv, lane, valid);
                u0 += dec_dot_sb<DEC_SCHEME>(wu0 + off_b, xv, lane, valid);
                g1 += dec_dot_sb<DEC_SCHEME>(wg1 + off_b, xv, lane, valid);
                u1 += dec_dot_sb<DEC_SCHEME>(wu1 + off_b, xv, lane, valid);
            }
        } else if (j0 < n) {
            unsigned long long sb_start = k0 >> 8ull;
            unsigned int n_sbs = (chunk + 255u) >> 8u;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = chunk - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh + s * 256u, lane, valid);
                unsigned long long off_b = (sb_start + (unsigned long long)s) * sb_b;
                g0 += dec_dot_sb<DEC_SCHEME>(wg0 + off_b, xv, lane, valid);
                u0 += dec_dot_sb<DEC_SCHEME>(wu0 + off_b, xv, lane, valid);
            }
        }
        if (k0 + 4096ull < k) __syncthreads();
    }

    if (j0 < n) {
        float sg0 = dec_warp_sum32(g0);
        float su0 = dec_warp_sum32(u0);
        if (lane == 0u) arena[out_off + r * n + j0] = dec_silu(sg0) * su0;
    }
    if (j1 < n) {
        float sg1 = dec_warp_sum32(g1);
        float su1 = dec_warp_sum32(u1);
        if (lane == 0u) arena[out_off + r * n + j1] = dec_silu(sg1) * su1;
    }
}

#elif DEC_BUILD_MODE == 5

// Fused Routed MoE Down + Qwen4MoeCombine (m == 1, top_k <= 8, k <= 2048, all 5 schemes).
// Grid (ceil(n / 16), 1, 1), Block (256, 1, 1), 2 cols/warp.
extern "C" __global__ void __launch_bounds__(256) dec_routed_combine_s(
    float* arena,
    unsigned long long k,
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
    if (top_k == 0ull || top_k > 8ull || k > 2048ull) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    __shared__ __attribute__((aligned(16))) float x_sh[4096];
    __shared__ unsigned int s_eid[8];
    __shared__ float s_prob[8];
    __shared__ float s_sgate;

    unsigned int tk = (unsigned int)top_k;
    if (tid < tk) {
        unsigned int idx_pos = dec_strided_idx(tid, (unsigned int)idx_width, (unsigned int)idx_row_stride);
        float ef = arena[idx_off + (unsigned long long)idx_pos];
        s_eid[tid] = (ef >= 0.0f) ? (unsigned int)ef : (unsigned int)num_experts;
        s_prob[tid] = arena[probs_off + (unsigned long long)tid];
    }
    if (tid == 0u) {
        s_sgate = 1.0f / (1.0f + expf(-arena[sgate_off]));
    }

    unsigned int k_u = (unsigned int)k;
    unsigned int total_x = tk * k_u;
    bool all_in_lds = (total_x <= 4096u);
    bool aligned4 = ((x_off & 3ull) == 0ull) && ((k_u & 3u) == 0u);
    if (all_in_lds) {
        dec_load_x_lds(arena + x_off, x_sh, total_x, tid, aligned4);
    }
    __syncthreads();

    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* w_base = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    unsigned int n_sbs = (k_u + 255u) >> 8u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (unsigned int slot = 0u; slot < tk; ++slot) {
        unsigned long long eid = (unsigned long long)s_eid[slot];
        if (!all_in_lds) {
            if (eid < num_experts) {
                dec_load_x_lds(arena + x_off + (unsigned long long)slot * k, x_sh, k_u, tid, aligned4);
            }
            __syncthreads();
        }
        if (eid >= num_experts) {
            if (!all_in_lds) __syncthreads();
            continue;
        }
        float prob = s_prob[slot];
        const float* x_slot = all_in_lds ? (x_sh + slot * k_u) : x_sh;
        const unsigned char* w_exp = w_base + eid * n * rb;
        const unsigned char* w0 = w_exp + j0 * rb;
        const unsigned char* w1 = w_exp + j1 * rb;
        if (j1 < n) {
            float d0 = 0.0f;
            float d1 = 0.0f;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = k_u - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_slot + s * 256u, lane, valid);
                unsigned long long off_b = (unsigned long long)s * sb_b;
                d0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
                d1 += dec_dot_sb<DEC_SCHEME>(w1 + off_b, xv, lane, valid);
            }
            acc0 = fmaf(prob, d0, acc0);
            acc1 = fmaf(prob, d1, acc1);
        } else if (j0 < n) {
            float d0 = 0.0f;
            for (unsigned int s = 0u; s < n_sbs; ++s) {
                unsigned int valid = k_u - s * 256u;
                if (valid > 256u) valid = 256u;
                DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_slot + s * 256u, lane, valid);
                unsigned long long off_b = (unsigned long long)s * sb_b;
                d0 += dec_dot_sb<DEC_SCHEME>(w0 + off_b, xv, lane, valid);
            }
            acc0 = fmaf(prob, d0, acc0);
        }
        if (!all_in_lds) __syncthreads();
    }

    if (j0 < n) {
        float out0 = dec_warp_sum32(acc0);
        if (lane == 0u) arena[out_off + j0] = out0 + arena[shared_off + j0] * s_sgate;
    }
    if (j1 < n) {
        float out1 = dec_warp_sum32(acc1);
        if (lane == 0u) arena[out_off + j1] = out1 + arena[shared_off + j1] * s_sgate;
    }
}

#elif DEC_BUILD_MODE == 6

// Dense multi-row verify GEMV (m == 2..8): Grid (ceil(n / 16), 1, 1), Block (256, 1, 1), 2 cols/warp.
// Decodes each superblock ONCE and multiplies across all m rows cached in x_sh[8][256] (8 KiB).
extern "C" __global__ void __launch_bounds__(256) dec_dense_rows_s(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int m_u = (unsigned int)m;
    if (m_u == 0u || m_u > 8u) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long j0 = (unsigned long long)blockIdx.x * 16ull + (unsigned long long)(warp * 2u);
    unsigned long long j1 = j0 + 1ull;

    unsigned long long rb = dec_row_bytes<DEC_SCHEME>(k);
    unsigned long long sb_b = dec_sb_bytes<DEC_SCHEME>();
    const unsigned char* w_base = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    const unsigned char* w0 = w_base + j0 * rb;
    const unsigned char* w1 = w_base + j1 * rb;

    __shared__ __attribute__((aligned(16))) float x_sh[8][256];
    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    unsigned long long n_sbs = (k + 255ull) >> 8ull;
    bool aligned4 = ((x_off & 3ull) == 0ull) && ((k & 3ull) == 0ull);
    for (unsigned long long sb = 0ull; sb < n_sbs; ++sb) {
        unsigned long long k0 = sb * 256ull;
        unsigned int valid = (unsigned int)((k - k0 > 256ull) ? 256ull : (k - k0));
        // Cooperatively load m_u rows of `valid` floats into x_sh[r][0..valid-1].
        if (aligned4 && ((valid & 3u) == 0u)) {
            unsigned int v4 = valid >> 2u;
            unsigned int total4 = m_u * v4;
            for (unsigned int idx = tid; idx < total4; idx += 256u) {
                unsigned int r = idx / v4;
                unsigned int c4 = (idx - r * v4) << 2u;
                *reinterpret_cast<float4*>(&x_sh[r][c4]) = *reinterpret_cast<const float4*>(
                    arena + x_off + (unsigned long long)r * k + k0 + (unsigned long long)c4
                );
            }
        } else {
            unsigned int total = m_u * valid;
            for (unsigned int idx = tid; idx < total; idx += 256u) {
                unsigned int r = idx / valid;
                unsigned int c = idx - r * valid;
                x_sh[r][c] = arena[x_off + (unsigned long long)r * k + k0 + (unsigned long long)c];
            }
        }
        __syncthreads();

        if (j0 < n) {
            float wl0[4], wh0[4], wl1[4], wh1[4];
            dec_unpack_w8<DEC_SCHEME>(w0 + sb * sb_b, lane, valid, wl0, wh0);
            if (j1 < n) {
                dec_unpack_w8<DEC_SCHEME>(w1 + sb * sb_b, lane, valid, wl1, wh1);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < 8u; ++r) {
                if (r < m_u) {
                    DecX8 xv = dec_load_x8_for_lane<DEC_SCHEME>(x_sh[r], lane, valid);
                    acc0[r] = fmaf(wl0[0], xv.a.x,
                              fmaf(wl0[1], xv.a.y,
                              fmaf(wl0[2], xv.a.z,
                              fmaf(wl0[3], xv.a.w,
                              fmaf(wh0[0], xv.b.x,
                              fmaf(wh0[1], xv.b.y,
                              fmaf(wh0[2], xv.b.z,
                              fmaf(wh0[3], xv.b.w, acc0[r]))))))));
                    if (j1 < n) {
                        acc1[r] = fmaf(wl1[0], xv.a.x,
                                  fmaf(wl1[1], xv.a.y,
                                  fmaf(wl1[2], xv.a.z,
                                  fmaf(wl1[3], xv.a.w,
                                  fmaf(wh1[0], xv.b.x,
                                  fmaf(wh1[1], xv.b.y,
                                  fmaf(wh1[2], xv.b.z,
                                  fmaf(wh1[3], xv.b.w, acc1[r]))))))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j0 < n) {
        #pragma unroll
        for (unsigned int r = 0u; r < 8u; ++r) {
            if (r < m_u) {
                float s0 = dec_warp_sum32(acc0[r]);
                if (lane == 0u) arena[out_off + (unsigned long long)r * n + j0] = s0;
            }
        }
    }
    if (j1 < n) {
        #pragma unroll
        for (unsigned int r = 0u; r < 8u; ++r) {
            if (r < m_u) {
                float s1 = dec_warp_sum32(acc1[r]);
                if (lane == 0u) arena[out_off + (unsigned long long)r * n + j1] = s1;
            }
        }
    }
}

#endif
