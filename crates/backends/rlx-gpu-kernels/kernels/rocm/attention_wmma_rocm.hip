// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Wave 43 RDNA3 (gfx11*) & RDNA4 (gfx12*) Wave32 WMMA FlashAttention-2 Prefill
// and GQA-Shared Split-KV Decode kernels.
//
// Build modes (selected via #define ATTN_BUILD_MODE from rlx-rocm):
//   0 (default): all entry points
//   1: attention_wmma_prefill_hd64   (head_dim == 64,  12.4 KiB LDS)
//   2: attention_wmma_prefill_hd128  (head_dim == 128, 21.4 KiB LDS)
//   3: attention_wmma_prefill_hd256  (head_dim == 256, 29.4 KiB LDS, <= 32 KiB 2 WG/CU!)
//   4: attention_gqa_decode_splitk_f32 + attention_gqa_decode_reduce_f32
//      (reads KV cache ONCE per GQA head group, coalesced LDS tile of 8 keys,
//       arbitrary head_dim <= 256, fills all CUs via split-KV)

#ifndef ATTN_BUILD_MODE
#define ATTN_BUILD_MODE 0
#endif

typedef _Float16 attn_half8 __attribute__((ext_vector_type(8)));
typedef _Float16 attn_half16 __attribute__((ext_vector_type(16)));
typedef float attn_float8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned int attn_wmma_row(unsigned int parity, int e) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return parity * 8u + (unsigned int)e;
#else
    return parity + (unsigned int)(e * 2);
#endif
}

// Compute D[16x16] = A[16x16] @ B[16x16]^T + C[16x16] using one Wave32.
// Caller invariant: a_base/b_base and row strides are multiples of 8 _Float16 (16 bytes).
__device__ __forceinline__ attn_float8 attn_wmma_16x16x16(
    const _Float16* a_base,
    unsigned int a_stride,
    const _Float16* b_base,
    unsigned int b_stride,
    unsigned int r16,
    unsigned int parity,
    attn_float8 acc
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    attn_half8 a_frag = *reinterpret_cast<const attn_half8*>(a_base + r16 * a_stride + parity * 8u);
    attn_half8 b_frag = *reinterpret_cast<const attn_half8*>(b_base + r16 * b_stride + parity * 8u);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    const _Float16* ar = a_base + r16 * a_stride;
    const _Float16* br = b_base + r16 * b_stride;
    attn_half8 a0 = *reinterpret_cast<const attn_half8*>(ar);
    attn_half8 a1 = *reinterpret_cast<const attn_half8*>(ar + 8u);
    attn_half8 b0 = *reinterpret_cast<const attn_half8*>(br);
    attn_half8 b1 = *reinterpret_cast<const attn_half8*>(br + 8u);
    attn_half16 a_frag = __builtin_shufflevector(
        a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    attn_half16 b_frag = __builtin_shufflevector(
        b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#else
    (void)a_base; (void)a_stride; (void)b_base; (void)b_stride; (void)r16; (void)parity;
    return acc;
#endif
}

__device__ __forceinline__ unsigned int attn_kvh(unsigned int h, unsigned int kv_group_size) {
    if (kv_group_size <= 1u) return h;
    if ((kv_group_size & (kv_group_size - 1u)) == 0u) {
        return h >> (__ffs((int)kv_group_size) - 1);
    }
    return h / kv_group_size;
}

__device__ __forceinline__ float attn_warp_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float attn_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

#if ATTN_BUILD_MODE == 0 || ATTN_BUILD_MODE == 1 || ATTN_BUILD_MODE == 2 || ATTN_BUILD_MODE == 3

// Tiled Wave32 WMMA FlashAttention-2 Prefill.
// Grid: (ceil(seq_q / 32), batch * heads, 1), Block: (256, 1, 1).
// Exact semantics parity with `attention_warp_gqa`:
//   - mask_kind: 0=None, 1=Causal, 2=Custom (binary >= 0.5), 3=SlidingWindow, 4=Bias (additive, <= -1e20 masked)
//   - softcap > 0: softcap * tanhf(score / softcap) pre-bias
//   - kv_group_size >= 1, kv_prefix_len >= 0 (split prefix/tail KV buffers)
//   - exact empty-tile skip via __syncthreads_or before loading K or V
template <int HD>
__device__ __forceinline__ void attention_wmma_prefill_impl(
    float* __restrict__ arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    float scale,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    unsigned int o_batch_stride,
    unsigned int o_head_stride,
    unsigned int o_seq_stride,
    float softcap,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len
) {
#if defined(__gfx1200__) || defined(__gfx1201__) \
    || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    constexpr unsigned int BR = 32u;
    constexpr unsigned int BC = 32u;
    constexpr int DK = (HD <= 128) ? HD : 128;
    constexpr int N_CHUNKS = HD / DK;
    constexpr int DK_HALF = DK / 2;
    constexpr int HD_PAD = HD + 8;
    constexpr int DK_PAD = DK + 8;
    constexpr int P_PAD = 40;
    constexpr int VT_PAD = 40;
    constexpr int DT_PER_CHUNK = DK / 64;
    constexpr int DT_TOTAL = N_CHUNKS * DT_PER_CHUNK;

    unsigned int q_block = blockIdx.x;
    unsigned int bh = blockIdx.y;
    if (bh >= batch * heads) return;
    unsigned int qi0 = q_block * BR;
    if (qi0 >= seq_q) return;

    unsigned int h = bh % heads;
    unsigned int b = bh / heads;
    unsigned int kvh = attn_kvh(h, kv_group_size);

    unsigned long long q_bh = (unsigned long long)q_off
        + (unsigned long long)b * (unsigned long long)q_batch_stride
        + (unsigned long long)h * (unsigned long long)q_head_stride;
    unsigned long long o_bh = (unsigned long long)out_off
        + (unsigned long long)b * (unsigned long long)o_batch_stride
        + (unsigned long long)h * (unsigned long long)o_head_stride;
    unsigned long long mask_bh = (unsigned long long)mask_off
        + (unsigned long long)b * (unsigned long long)mask_batch_stride
        + (unsigned long long)h * (unsigned long long)mask_head_stride;

    unsigned long long k_bh = (kv_prefix_len == 0u)
        ? ((unsigned long long)k_off
            + (unsigned long long)b * (unsigned long long)k_batch_stride
            + (unsigned long long)kvh * (unsigned long long)k_head_stride)
        : ((unsigned long long)k_off
            + (unsigned long long)b * ((unsigned long long)(seq_k - kv_prefix_len) * (unsigned long long)k_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)k_head_stride);
    unsigned long long v_bh = (kv_prefix_len == 0u)
        ? ((unsigned long long)v_off
            + (unsigned long long)b * (unsigned long long)v_batch_stride
            + (unsigned long long)kvh * (unsigned long long)v_head_stride)
        : ((unsigned long long)v_off
            + (unsigned long long)b * ((unsigned long long)(seq_k - kv_prefix_len) * (unsigned long long)v_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)v_head_stride);
    unsigned long long k_prefix_bh = (kv_prefix_len == 0u)
        ? 0ull
        : ((unsigned long long)k_prefix_off
            + (unsigned long long)b * ((unsigned long long)kv_prefix_len * (unsigned long long)k_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)k_head_stride);
    unsigned long long v_prefix_bh = (kv_prefix_len == 0u)
        ? 0ull
        : ((unsigned long long)v_prefix_off
            + (unsigned long long)b * ((unsigned long long)kv_prefix_len * (unsigned long long)v_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)v_head_stride);

    __shared__ __attribute__((aligned(16))) _Float16 s_q[BR][HD_PAD];
    __shared__ __attribute__((aligned(16))) _Float16 s_p[BR][P_PAD];
    __shared__ __attribute__((aligned(16))) union {
        _Float16 k_half[BC][DK_PAD];
        float scores[BR][36];
        _Float16 vt_half[DK][VT_PAD];
    } s_kv;
    __shared__ float row_max[BR];
    __shared__ float row_sum[BR];
    __shared__ float rescale[BR];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;   // 0..7
    unsigned int lane = tid & 31u;   // 0..31
    unsigned int mw = warp >> 2u;    // 0..1 (Q 16-row tile)
    unsigned int dw = warp & 3u;     // 0..3 (D tile / QK split)
    unsigned int kw = dw & 1u;       // 0..1 (K 16-col tile in Q@K^T)
    unsigned int dkw = dw >> 1u;     // 0..1 (K-dim half split in Q@K^T)
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    if (tid < BR) {
        row_max[tid] = -3.4e38f;
        row_sum[tid] = 0.0f;
        rescale[tid] = 0.0f;
    }

    // Cooperative coalesced load of Q tile [BR, HD] -> FP16 LDS.
    #pragma unroll
    for (unsigned int idx = tid; idx < BR * (unsigned int)HD; idx += 256u) {
        unsigned int r = idx / (unsigned int)HD;
        unsigned int d = idx - r * (unsigned int)HD;
        unsigned int qi = qi0 + r;
        float qv = (qi < seq_q)
            ? arena[q_bh + (unsigned long long)qi * (unsigned long long)q_seq_stride + (unsigned long long)d]
            : 0.0f;
        s_q[r][d] = (_Float16)qv;
    }
    __syncthreads();

    attn_float8 o_acc[DT_TOTAL];
    #pragma unroll
    for (int i = 0; i < DT_TOTAL; ++i) {
        o_acc[i] = attn_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    unsigned int q_offset_abs = (seq_k >= seq_q) ? (seq_k - seq_q) : 0u;
    unsigned int q_last = qi0 + BR - 1u;
    if (q_last >= seq_q) q_last = seq_q - 1u;
    unsigned int q_pos_min = qi0 + q_offset_abs;
    unsigned int q_pos_max = q_last + q_offset_abs;

    unsigned int n_kv = (seq_k + BC - 1u) / BC;
    unsigned int kt_begin = 0u;
    unsigned int kt_end = n_kv;
    if (mask_kind == 1u) {
        unsigned int lim = q_pos_max + 1u;
        unsigned int lim_tiles = (lim + BC - 1u) / BC;
        if (lim_tiles < kt_end) kt_end = lim_tiles;
    } else if (mask_kind == 3u) {
        unsigned int win_min = (q_pos_min > window) ? (q_pos_min - window) : 0u;
        kt_begin = win_min / BC;
        unsigned int lim = q_pos_max + 1u;
        unsigned int lim_tiles = (lim + BC - 1u) / BC;
        if (lim_tiles < kt_end) kt_end = lim_tiles;
    }

    // Precompute mask row bases for the 4 Q-rows this warp handles in softmax.
    unsigned int sm_r0 = warp * 4u;
    unsigned long long mask_row_base[4];
    unsigned int q_pos_row[4];
    bool q_valid_row[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        unsigned int qi = qi0 + sm_r0 + (unsigned int)rr;
        q_valid_row[rr] = (qi < seq_q);
        q_pos_row[rr] = qi + q_offset_abs;
        mask_row_base[rr] = mask_bh + (unsigned long long)qi * (unsigned long long)seq_q_stride;
    }

    for (unsigned int kt = kt_begin; kt < kt_end; ++kt) {
        unsigned int kc0 = kt * BC;
        unsigned int s_lane = kc0 + lane;

        // Evaluate mask / bias for this KV tile in registers; skip all-masked tiles
        // before issuing ANY K or V memory reads or WMMA instructions.
        bool valid[4];
        float bias_r[4];
        int any_v = 0;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            bool v = q_valid_row[rr] && (s_lane < seq_k);
            float bv = 0.0f;
            if (v) {
                if (mask_kind == 1u) {
                    v = (s_lane <= q_pos_row[rr]);
                } else if (mask_kind == 3u) {
                    v = (s_lane <= q_pos_row[rr]) && (q_pos_row[rr] - s_lane <= window);
                } else if (mask_kind == 2u) {
                    v = (arena[mask_row_base[rr] + (unsigned long long)s_lane * (unsigned long long)seq_k_stride] >= 0.5f);
                } else if (mask_kind == 4u) {
                    bv = arena[mask_row_base[rr] + (unsigned long long)s_lane * (unsigned long long)seq_k_stride];
                    v = (bv > -1.0e20f);
                }
            }
            valid[rr] = v;
            bias_r[rr] = bv;
            any_v |= v ? 1 : 0;
        }
        if (!__syncthreads_or(any_v)) {
            continue;
        }

        // Phase A: S[32x32] = Q[32xHD] @ K[32xHD]^T via Wave32 WMMA in DK chunks.
        attn_float8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < N_CHUNKS; ++c) {
            unsigned int d0 = (unsigned int)(c * DK);
            #pragma unroll
            for (unsigned int idx = tid; idx < BC * (unsigned int)DK; idx += 256u) {
                unsigned int kc = idx / (unsigned int)DK;
                unsigned int dl = idx - kc * (unsigned int)DK;
                unsigned int s = kc0 + kc;
                float kv = 0.0f;
                if (s < seq_k) {
                    unsigned long long k_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                        ? ((kv_prefix_len == 0u ? k_bh : k_prefix_bh) + (unsigned long long)s * (unsigned long long)k_seq_stride)
                        : (k_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)k_seq_stride);
                    kv = arena[k_row + (unsigned long long)(d0 + dl)];
                }
                s_kv.k_half[kc][dl] = (_Float16)kv;
            }
            __syncthreads();

            unsigned int kk0 = dkw * (unsigned int)DK_HALF;
            #pragma unroll
            for (unsigned int kk = 0u; kk < (unsigned int)DK_HALF; kk += 16u) {
                s_acc = attn_wmma_16x16x16(
                    &s_q[mw * 16u][d0 + kk0 + kk], (unsigned int)HD_PAD,
                    &s_kv.k_half[kw * 16u][kk0 + kk], (unsigned int)DK_PAD,
                    r16, parity, s_acc
                );
            }
            __syncthreads();
        }

        // Phase B: Reduce dkw=0 + dkw=1 into s_kv.scores[32][36], then warp-parallel softmax.
        if (dkw == 1u) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int r = mw * 16u + attn_wmma_row(parity, e);
                s_kv.scores[r][kw * 16u + r16] = s_acc[e];
            }
        }
        __syncthreads();

        if (dkw == 0u) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int r = mw * 16u + attn_wmma_row(parity, e);
                unsigned int col = kw * 16u + r16;
                s_kv.scores[r][col] = s_acc[e] + s_kv.scores[r][col];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            unsigned int r = sm_r0 + (unsigned int)rr;
            float sc = -3.4e38f;
            if (valid[rr]) {
                sc = s_kv.scores[r][lane] * scale;
                if (softcap > 0.0f) {
                    sc = softcap * tanhf(sc / softcap);
                }
                if (mask_kind == 4u) {
                    sc += bias_r[rr];
                }
            }
            float t_max = attn_warp_max32(sc);
            float m_old = row_max[r];
            float m_new = fmaxf(m_old, t_max);
            float rs = (m_old <= -1e30f || m_new <= -1e30f) ? 0.0f : expf(m_old - m_new);
            float p = (!valid[rr] || sc <= -1e30f || m_new <= -1e30f) ? 0.0f : expf(sc - m_new);
            float t_sum = attn_warp_sum32(p);
            s_p[r][lane] = (_Float16)p;
            if (lane == 0u) {
                row_max[r] = m_new;
                row_sum[r] = row_sum[r] * rs + t_sum;
                rescale[r] = rs;
            }
        }
        __syncthreads();

        // Rescale running O accumulators before adding P @ V.
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float rs = rescale[mw * 16u + attn_wmma_row(parity, e)];
            #pragma unroll
            for (int i = 0; i < DT_TOTAL; ++i) {
                o_acc[i][e] *= rs;
            }
        }

        // Phase C: O[32xHD] += P[32x32] @ V[32xHD] via Wave32 WMMA in DK chunks.
        #pragma unroll
        for (int c = 0; c < N_CHUNKS; ++c) {
            unsigned int d0 = (unsigned int)(c * DK);
            #pragma unroll
            for (unsigned int idx = tid; idx < BC * (unsigned int)DK; idx += 256u) {
                unsigned int kc = idx / (unsigned int)DK;
                unsigned int dl = idx - kc * (unsigned int)DK;
                unsigned int s = kc0 + kc;
                float vv = 0.0f;
                if (s < seq_k) {
                    unsigned long long v_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                        ? ((kv_prefix_len == 0u ? v_bh : v_prefix_bh) + (unsigned long long)s * (unsigned long long)v_seq_stride)
                        : (v_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)v_seq_stride);
                    vv = arena[v_row + (unsigned long long)(d0 + dl)];
                }
                s_kv.vt_half[dl][kc] = (_Float16)vv;
            }
            __syncthreads();

            #pragma unroll
            for (int dt = 0; dt < DT_PER_CHUNK; ++dt) {
                unsigned int d_local = dw * (unsigned int)(DT_PER_CHUNK * 16) + (unsigned int)(dt * 16);
                attn_float8 acc = o_acc[c * DT_PER_CHUNK + dt];
                #pragma unroll
                for (unsigned int kk = 0u; kk < BC; kk += 16u) {
                    acc = attn_wmma_16x16x16(
                        &s_p[mw * 16u][kk], (unsigned int)P_PAD,
                        &s_kv.vt_half[d_local][kk], (unsigned int)VT_PAD,
                        r16, parity, acc
                    );
                }
                o_acc[c * DT_PER_CHUNK + dt] = acc;
            }
            __syncthreads();
        }
    }

    // Final normalization and write-back.
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned int r = mw * 16u + attn_wmma_row(parity, e);
        unsigned int qi = qi0 + r;
        if (qi < seq_q) {
            float l = row_sum[r];
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            unsigned long long o_row = o_bh + (unsigned long long)qi * (unsigned long long)o_seq_stride;
            #pragma unroll
            for (int c = 0; c < N_CHUNKS; ++c) {
                #pragma unroll
                for (int dt = 0; dt < DT_PER_CHUNK; ++dt) {
                    unsigned int d_col = (unsigned int)(c * DK)
                        + dw * (unsigned int)(DT_PER_CHUNK * 16)
                        + (unsigned int)(dt * 16)
                        + r16;
                    arena[o_row + (unsigned long long)d_col] = o_acc[c * DT_PER_CHUNK + dt][e] * inv_l;
                }
            }
        }
    }
#endif
}

#endif // ATTN_BUILD_MODE 0..3

#if ATTN_BUILD_MODE == 0 || ATTN_BUILD_MODE == 1
extern "C" __global__ void __launch_bounds__(256) attention_wmma_prefill_hd64(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    unsigned int o_batch_stride,
    unsigned int o_head_stride,
    unsigned int o_seq_stride,
    unsigned int softcap_bits,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len
) {
    if (head_dim != 64u) return;
    attention_wmma_prefill_impl<64>(
        arena, batch, heads, seq_q, seq_k, q_off, k_off, v_off, out_off,
        mask_off, mask_kind, __int_as_float((int)scale_bits), window,
        seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
        q_batch_stride, q_head_stride, q_seq_stride,
        k_batch_stride, k_head_stride, k_seq_stride,
        v_batch_stride, v_head_stride, v_seq_stride,
        o_batch_stride, o_head_stride, o_seq_stride,
        __int_as_float((int)softcap_bits), kv_group_size,
        k_prefix_off, v_prefix_off, kv_prefix_len
    );
}
#endif

#if ATTN_BUILD_MODE == 0 || ATTN_BUILD_MODE == 2
extern "C" __global__ void __launch_bounds__(256) attention_wmma_prefill_hd128(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    unsigned int o_batch_stride,
    unsigned int o_head_stride,
    unsigned int o_seq_stride,
    unsigned int softcap_bits,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len
) {
    if (head_dim != 128u) return;
    attention_wmma_prefill_impl<128>(
        arena, batch, heads, seq_q, seq_k, q_off, k_off, v_off, out_off,
        mask_off, mask_kind, __int_as_float((int)scale_bits), window,
        seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
        q_batch_stride, q_head_stride, q_seq_stride,
        k_batch_stride, k_head_stride, k_seq_stride,
        v_batch_stride, v_head_stride, v_seq_stride,
        o_batch_stride, o_head_stride, o_seq_stride,
        __int_as_float((int)softcap_bits), kv_group_size,
        k_prefix_off, v_prefix_off, kv_prefix_len
    );
}
#endif

#if ATTN_BUILD_MODE == 0 || ATTN_BUILD_MODE == 3
extern "C" __global__ void __launch_bounds__(256) attention_wmma_prefill_hd256(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    unsigned int o_batch_stride,
    unsigned int o_head_stride,
    unsigned int o_seq_stride,
    unsigned int softcap_bits,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len
) {
    if (head_dim != 256u) return;
    attention_wmma_prefill_impl<256>(
        arena, batch, heads, seq_q, seq_k, q_off, k_off, v_off, out_off,
        mask_off, mask_kind, __int_as_float((int)scale_bits), window,
        seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
        q_batch_stride, q_head_stride, q_seq_stride,
        k_batch_stride, k_head_stride, k_seq_stride,
        v_batch_stride, v_head_stride, v_seq_stride,
        o_batch_stride, o_head_stride, o_seq_stride,
        __int_as_float((int)softcap_bits), kv_group_size,
        k_prefix_off, v_prefix_off, kv_prefix_len
    );
}
#endif

#if ATTN_BUILD_MODE == 0 || ATTN_BUILD_MODE == 4

// GQA-Shared Split-KV Decode Attention (Part 1).
// Grid:  (num_splits, batch * n_kv_heads * q_subgroups * seq_q, 1)
// Block: (256, 1, 1) = 8 Wave32 warps, 1 warp per Q-head in the GQA subgroup (up to 8 Q-heads).
// Cooperatively loads up to 8 valid K/V vectors ONCE into LDS (16 KiB for HD=256),
// cutting KV DRAM reads by up to kv_group_size (8x on Qwen4-35B-A3B!) and filling all CUs.
template <int EPL>
__device__ __forceinline__ void attention_gqa_decode_splitk_impl(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    float (*s_k)[256],
    float (*s_v)[256],
    unsigned int* s_valid_s,
    float* s_shared_bias,
    unsigned int* s_nv_ptr,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    float scale,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    float softcap,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len,
    unsigned int num_splits
) {
    constexpr unsigned int BK = 8u;
    constexpr unsigned int STRIDE_D = (unsigned int)(EPL * 32);

    unsigned int split = blockIdx.x;
    if (split >= num_splits) return;

    unsigned int gsz = (kv_group_size > 1u) ? kv_group_size : 1u;
    unsigned int n_kv_heads = heads / gsz;
    unsigned int q_subgroups = (gsz + 7u) >> 3u;

    unsigned int y = blockIdx.y;
    unsigned int qi = y % seq_q;
    unsigned int y1 = y / seq_q;
    unsigned int qsg = y1 % q_subgroups;
    unsigned int y2 = y1 / q_subgroups;
    unsigned int kvh = y2 % n_kv_heads;
    unsigned int b = y2 / n_kv_heads;
    if (b >= batch) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u; // 0..7
    unsigned int lane = tid & 31u; // 0..31
    unsigned int g_local = qsg * 8u + warp;
    bool h_valid = (g_local < gsz);
    unsigned int h = kvh * gsz + g_local;
    if (h >= heads) h_valid = false;

    unsigned int q_pos = (seq_k >= seq_q) ? (qi + (seq_k - seq_q)) : qi;

    unsigned long long q_base = (unsigned long long)q_off
        + (unsigned long long)b * (unsigned long long)q_batch_stride
        + (unsigned long long)h * (unsigned long long)q_head_stride
        + (unsigned long long)qi * (unsigned long long)q_seq_stride;
    unsigned long long mask_partial = (unsigned long long)mask_off
        + (unsigned long long)b * (unsigned long long)mask_batch_stride
        + (unsigned long long)(mask_head_stride == 0u ? 0u : h) * (unsigned long long)mask_head_stride
        + (unsigned long long)qi * (unsigned long long)seq_q_stride;

    unsigned long long k_bh = (kv_prefix_len == 0u)
        ? ((unsigned long long)k_off
            + (unsigned long long)b * (unsigned long long)k_batch_stride
            + (unsigned long long)kvh * (unsigned long long)k_head_stride)
        : ((unsigned long long)k_off
            + (unsigned long long)b * ((unsigned long long)(seq_k - kv_prefix_len) * (unsigned long long)k_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)k_head_stride);
    unsigned long long v_bh = (kv_prefix_len == 0u)
        ? ((unsigned long long)v_off
            + (unsigned long long)b * (unsigned long long)v_batch_stride
            + (unsigned long long)kvh * (unsigned long long)v_head_stride)
        : ((unsigned long long)v_off
            + (unsigned long long)b * ((unsigned long long)(seq_k - kv_prefix_len) * (unsigned long long)v_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)v_head_stride);
    unsigned long long k_prefix_bh = (kv_prefix_len == 0u)
        ? 0ull
        : ((unsigned long long)k_prefix_off
            + (unsigned long long)b * ((unsigned long long)kv_prefix_len * (unsigned long long)k_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)k_head_stride);
    unsigned long long v_prefix_bh = (kv_prefix_len == 0u)
        ? 0ull
        : ((unsigned long long)v_prefix_off
            + (unsigned long long)b * ((unsigned long long)kv_prefix_len * (unsigned long long)v_seq_stride)
            + (unsigned long long)kvh * (unsigned long long)v_head_stride);

    float q_reg[EPL];
    float o_acc[EPL];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        unsigned int d = (unsigned int)e * 32u + lane;
        q_reg[e] = (h_valid && d < head_dim) ? arena[q_base + (unsigned long long)d] : 0.0f;
        o_acc[e] = 0.0f;
    }

    unsigned int chunk = (seq_k + num_splits - 1u) / num_splits;
    unsigned int s_begin = split * chunk;
    if (s_begin > seq_k) s_begin = seq_k;
    unsigned int s_end = s_begin + chunk;
    if (s_end > seq_k) s_end = seq_k;

    if (mask_kind == 1u) {
        if (q_pos + 1u < s_end) s_end = q_pos + 1u;
    } else if (mask_kind == 3u) {
        unsigned int win_start = (q_pos > window) ? (q_pos - window) : 0u;
        if (win_start > s_begin) s_begin = win_start;
        if (q_pos + 1u < s_end) s_end = q_pos + 1u;
    }

    float m = -3.4e38f;
    float l = 0.0f;
    bool shared_mask = (mask_kind == 0u || mask_kind == 1u || mask_kind == 3u || mask_head_stride == 0u);

    for (unsigned int s0 = s_begin; s0 < s_end; s0 += BK) {
        unsigned int cnt = s_end - s0;
        if (cnt > BK) cnt = BK;

        if (shared_mask) {
            if (tid == 0u) {
                unsigned int nv = 0u;
                for (unsigned int j = 0u; j < cnt; ++j) {
                    unsigned int s = s0 + j;
                    bool ok = true;
                    float bv = 0.0f;
                    if (mask_kind == 2u) {
                        ok = (arena[mask_partial + (unsigned long long)s * (unsigned long long)seq_k_stride] >= 0.5f);
                    } else if (mask_kind == 4u) {
                        bv = arena[mask_partial + (unsigned long long)s * (unsigned long long)seq_k_stride];
                        ok = (bv > -1.0e20f);
                    }
                    if (ok) {
                        s_valid_s[nv] = s;
                        s_shared_bias[nv] = bv;
                        nv += 1u;
                    }
                }
                *s_nv_ptr = nv;
            }
            __syncthreads();
            unsigned int nv = *s_nv_ptr;
            if (nv == 0u) {
                __syncthreads();
                continue;
            }

            // Cooperatively load `nv` valid K and V vectors once for all 8 Q-heads.
            for (unsigned int j = 0u; j < nv; ++j) {
                unsigned int s = s_valid_s[j];
                unsigned long long k_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                    ? ((kv_prefix_len == 0u ? k_bh : k_prefix_bh) + (unsigned long long)s * (unsigned long long)k_seq_stride)
                    : (k_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)k_seq_stride);
                unsigned long long v_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                    ? ((kv_prefix_len == 0u ? v_bh : v_prefix_bh) + (unsigned long long)s * (unsigned long long)v_seq_stride)
                    : (v_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)v_seq_stride);
                if (tid < head_dim) {
                    s_k[j][tid] = arena[k_row + (unsigned long long)tid];
                    s_v[j][tid] = arena[v_row + (unsigned long long)tid];
                } else if (tid < STRIDE_D) {
                    s_k[j][tid] = 0.0f;
                    s_v[j][tid] = 0.0f;
                }
            }
            __syncthreads();

            if (h_valid) {
                float sc[BK];
                float t_max = -3.4e38f;
                for (unsigned int j = 0u; j < nv; ++j) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < EPL; ++e) {
                        dot = fmaf(q_reg[e], s_k[j][(unsigned int)e * 32u + lane], dot);
                    }
                    dot = attn_warp_sum32(dot) * scale;
                    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
                    if (mask_kind == 4u) dot += s_shared_bias[j];
                    sc[j] = dot;
                    t_max = fmaxf(t_max, dot);
                }
                float m_new = fmaxf(m, t_max);
                float e_old = (m <= -1e30f || m_new <= -1e30f) ? 0.0f : expf(m - m_new);
                l *= e_old;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    o_acc[e] *= e_old;
                }
                for (unsigned int j = 0u; j < nv; ++j) {
                    float w = (sc[j] <= -1e30f || m_new <= -1e30f) ? 0.0f : expf(sc[j] - m_new);
                    l += w;
                    #pragma unroll
                    for (int e = 0; e < EPL; ++e) {
                        o_acc[e] = fmaf(w, s_v[j][(unsigned int)e * 32u + lane], o_acc[e]);
                    }
                }
                m = m_new;
            }
            __syncthreads();
        } else {
            // Head-varying mask_kind 2 or 4: load all `cnt` K/V rows cooperatively, mask per warp.
            for (unsigned int j = 0u; j < cnt; ++j) {
                unsigned int s = s0 + j;
                unsigned long long k_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                    ? ((kv_prefix_len == 0u ? k_bh : k_prefix_bh) + (unsigned long long)s * (unsigned long long)k_seq_stride)
                    : (k_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)k_seq_stride);
                unsigned long long v_row = (kv_prefix_len == 0u || s < kv_prefix_len)
                    ? ((kv_prefix_len == 0u ? v_bh : v_prefix_bh) + (unsigned long long)s * (unsigned long long)v_seq_stride)
                    : (v_bh + (unsigned long long)(s - kv_prefix_len) * (unsigned long long)v_seq_stride);
                if (tid < head_dim) {
                    s_k[j][tid] = arena[k_row + (unsigned long long)tid];
                    s_v[j][tid] = arena[v_row + (unsigned long long)tid];
                } else if (tid < STRIDE_D) {
                    s_k[j][tid] = 0.0f;
                    s_v[j][tid] = 0.0f;
                }
            }
            __syncthreads();

            if (h_valid) {
                float sc[BK];
                bool ok_k[BK];
                float t_max = -3.4e38f;
                for (unsigned int j = 0u; j < cnt; ++j) {
                    unsigned int s = s0 + j;
                    bool ok = true;
                    float bv = 0.0f;
                    if (mask_kind == 2u) {
                        ok = (arena[mask_partial + (unsigned long long)s * (unsigned long long)seq_k_stride] >= 0.5f);
                    } else if (mask_kind == 4u) {
                        bv = arena[mask_partial + (unsigned long long)s * (unsigned long long)seq_k_stride];
                        ok = (bv > -1.0e20f);
                    }
                    ok_k[j] = ok;
                    if (ok) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            dot = fmaf(q_reg[e], s_k[j][(unsigned int)e * 32u + lane], dot);
                        }
                        dot = attn_warp_sum32(dot) * scale;
                        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
                        if (mask_kind == 4u) dot += bv;
                        sc[j] = dot;
                        t_max = fmaxf(t_max, dot);
                    } else {
                        sc[j] = -3.4e38f;
                    }
                }
                if (t_max > -1e30f) {
                    float m_new = fmaxf(m, t_max);
                    float e_old = (m <= -1e30f) ? 0.0f : expf(m - m_new);
                    l *= e_old;
                    #pragma unroll
                    for (int e = 0; e < EPL; ++e) {
                        o_acc[e] *= e_old;
                    }
                    for (unsigned int j = 0u; j < cnt; ++j) {
                        if (!ok_k[j]) continue;
                        float w = (sc[j] <= -1e30f) ? 0.0f : expf(sc[j] - m_new);
                        l += w;
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            o_acc[e] = fmaf(w, s_v[j][(unsigned int)e * 32u + lane], o_acc[e]);
                        }
                    }
                    m = m_new;
                }
            }
            __syncthreads();
        }
    }

    if (h_valid) {
        unsigned long long row_idx = ((unsigned long long)b * (unsigned long long)heads + (unsigned long long)h)
            * (unsigned long long)seq_q + (unsigned long long)qi;
        unsigned long long rec_stride = (unsigned long long)head_dim + 2ull;
        float* rec = scratch + (row_idx * (unsigned long long)num_splits + (unsigned long long)split) * rec_stride;
        if (lane == 0u) {
            rec[0] = m;
            rec[1] = l;
        }
        #pragma unroll
        for (int e = 0; e < EPL; ++e) {
            unsigned int d = (unsigned int)e * 32u + lane;
            if (d < head_dim) {
                rec[2u + d] = o_acc[e];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) attention_gqa_decode_splitk_f32(
    const float* arena,
    float* scratch,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int seq_q_stride,
    unsigned int seq_k_stride,
    unsigned int mask_batch_stride,
    unsigned int mask_head_stride,
    unsigned int q_batch_stride,
    unsigned int q_head_stride,
    unsigned int q_seq_stride,
    unsigned int k_batch_stride,
    unsigned int k_head_stride,
    unsigned int k_seq_stride,
    unsigned int v_batch_stride,
    unsigned int v_head_stride,
    unsigned int v_seq_stride,
    unsigned int softcap_bits,
    unsigned int kv_group_size,
    unsigned int k_prefix_off,
    unsigned int v_prefix_off,
    unsigned int kv_prefix_len,
    unsigned int num_splits
) {
    if (head_dim > 256u || num_splits == 0u || num_splits > 64u) return;
    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];
    __shared__ unsigned int s_valid_s[8];
    __shared__ float s_shared_bias[8];
    __shared__ unsigned int s_nv;
    float scale = __int_as_float((int)scale_bits);
    float softcap = __int_as_float((int)softcap_bits);
    if (head_dim <= 64u) {
        attention_gqa_decode_splitk_impl<2>(
            arena, scratch, s_k, s_v, s_valid_s, s_shared_bias, &s_nv,
            batch, heads, seq_q, seq_k, head_dim,
            q_off, k_off, v_off, mask_off, mask_kind, scale, window,
            seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
            q_batch_stride, q_head_stride, q_seq_stride,
            k_batch_stride, k_head_stride, k_seq_stride,
            v_batch_stride, v_head_stride, v_seq_stride,
            softcap, kv_group_size, k_prefix_off, v_prefix_off, kv_prefix_len, num_splits
        );
    } else if (head_dim <= 128u) {
        attention_gqa_decode_splitk_impl<4>(
            arena, scratch, s_k, s_v, s_valid_s, s_shared_bias, &s_nv,
            batch, heads, seq_q, seq_k, head_dim,
            q_off, k_off, v_off, mask_off, mask_kind, scale, window,
            seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
            q_batch_stride, q_head_stride, q_seq_stride,
            k_batch_stride, k_head_stride, k_seq_stride,
            v_batch_stride, v_head_stride, v_seq_stride,
            softcap, kv_group_size, k_prefix_off, v_prefix_off, kv_prefix_len, num_splits
        );
    } else {
        attention_gqa_decode_splitk_impl<8>(
            arena, scratch, s_k, s_v, s_valid_s, s_shared_bias, &s_nv,
            batch, heads, seq_q, seq_k, head_dim,
            q_off, k_off, v_off, mask_off, mask_kind, scale, window,
            seq_q_stride, seq_k_stride, mask_batch_stride, mask_head_stride,
            q_batch_stride, q_head_stride, q_seq_stride,
            k_batch_stride, k_head_stride, k_seq_stride,
            v_batch_stride, v_head_stride, v_seq_stride,
            softcap, kv_group_size, k_prefix_off, v_prefix_off, kv_prefix_len, num_splits
        );
    }
}

// GQA-Shared Split-KV Decode Attention (Part 2: Reduction).
// Grid: (batch * heads * seq_q, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) attention_gqa_decode_reduce_f32(
    float* arena,
    const float* scratch,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int out_off,
    unsigned int o_batch_stride,
    unsigned int o_head_stride,
    unsigned int o_seq_stride,
    unsigned int num_splits
) {
    if (num_splits == 0u || num_splits > 64u) return;
    unsigned int row = blockIdx.x;
    unsigned int total = batch * heads * seq_q;
    if (row >= total) return;

    unsigned int qi = row % seq_q;
    unsigned int q1 = row / seq_q;
    unsigned int h = q1 % heads;
    unsigned int b = q1 / heads;
    unsigned int tid = threadIdx.x;

    unsigned long long rec_stride = (unsigned long long)head_dim + 2ull;
    const float* base_rec = scratch + (unsigned long long)row * (unsigned long long)num_splits * rec_stride;

    __shared__ float s_m[64];
    __shared__ float s_w[64];
    __shared__ float s_inv_l;

    if (tid < num_splits) {
        s_m[tid] = base_rec[(unsigned long long)tid * rec_stride];
    }
    __syncthreads();

    if (tid == 0u) {
        float m_all = -3.4e38f;
        for (unsigned int s = 0u; s < num_splits; ++s) {
            m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        for (unsigned int s = 0u; s < num_splits; ++s) {
            float ms = s_m[s];
            float w = (ms <= -1e30f || m_all <= -1e30f) ? 0.0f : expf(ms - m_all);
            s_w[s] = w;
            l_all += w * base_rec[(unsigned long long)s * rec_stride + 1ull];
        }
        s_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        for (unsigned int s = 0u; s < num_splits; ++s) {
            float w = s_w[s];
            if (w != 0.0f) {
                acc = fmaf(w, base_rec[(unsigned long long)s * rec_stride + 2ull + (unsigned long long)tid], acc);
            }
        }
        unsigned long long o_base = (unsigned long long)out_off
            + (unsigned long long)b * (unsigned long long)o_batch_stride
            + (unsigned long long)h * (unsigned long long)o_head_stride
            + (unsigned long long)qi * (unsigned long long)o_seq_stride;
        arena[o_base + (unsigned long long)tid] = acc * s_inv_l;
    }
}
#endif
