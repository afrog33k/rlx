// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
// Capture-safe Wave32 WMMA grouped MoE & dense GGUF GEMM for AMD RDNA3 (gfx11*) and RDNA4 (gfx12*).
// Supports Q4_K (0, K%256==0), Q5_K (1, K%256==0), Q6_K (2, K%256==0),
// IQ4_XS (7, K%256==0), NVFP4 (11, K%128==0), Q8_0 (20, K%128==0).

typedef _Float16 wmma_half16 __attribute__((ext_vector_type(16)));
typedef _Float16 wmma_half8 __attribute__((ext_vector_type(8)));
typedef float wmma_float8 __attribute__((ext_vector_type(8)));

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

#define GMMA_BM 128u
#define GMMA_GROUPED_BM 32u
#define GMMA_BN 64u
#define GMMA_BK 128u
#define GMMA_PAD 8u
#define GMMA_PLAN_MAX_E 512u

extern "C" __global__ void gguf_grouped_plan(
    float* arena,
    unsigned long long idx_f32_off,
    unsigned long long scratch_u32_off,
    unsigned int m,
    unsigned int E,
    unsigned int bm,
    unsigned int idx_width,
    unsigned int idx_row_stride
) {
    __shared__ unsigned int s_cnt[GMMA_PLAN_MAX_E];
    unsigned int t = threadIdx.x;
    unsigned int nb = blockDim.x;
    if (E > GMMA_PLAN_MAX_E) return;

    for (unsigned int e = t; e < E; e += nb) {
        s_cnt[e] = 0u;
    }
    __syncthreads();

    for (unsigned int i = t; i < m; i += nb) {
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

    unsigned int* sc = reinterpret_cast<unsigned int*>(arena) + scratch_u32_off;
    unsigned int* plan_off = sc + 1u;
    unsigned int* plan_perm = plan_off + (E + 1u);
    unsigned int max_tasks = E + (m + bm - 1u) / bm;
    unsigned int* task_e = plan_perm + m;
    unsigned int* task_base = task_e + max_tasks;

    if (t == 0u) {
        unsigned int acc = 0u;
        for (unsigned int e = 0u; e < E; ++e) {
            plan_off[e] = acc;
            acc += s_cnt[e];
        }
        plan_off[E] = acc;
        for (unsigned int e = 0u; e < E; ++e) {
            s_cnt[e] = plan_off[e];
        }
        unsigned int task = 0u;
        for (unsigned int e = 0u; e < E; ++e) {
            unsigned int c = plan_off[e + 1u] - plan_off[e];
            unsigned int tiles = (c + bm - 1u) / bm;
            for (unsigned int tl = 0u; tl < tiles && task < max_tasks; ++tl, ++task) {
                task_e[task] = e;
                task_base[task] = plan_off[e] + tl * bm;
            }
        }
        sc[0] = task;
    }
    __syncthreads();

    for (unsigned int i = t; i < m; i += nb) {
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

__device__ __forceinline__ void gmma_get_scale_min_k4(
    const unsigned char* q, unsigned int j, unsigned int& sc, unsigned int& mn
) {
    if (j < 4u) {
        sc = (unsigned int)q[j] & 63u;
        mn = (unsigned int)q[j + 4u] & 63u;
    } else {
        sc = ((unsigned int)q[j + 4u] & 0x0Fu) | ((((unsigned int)q[j - 4u] >> 6u) & 3u) << 4u);
        mn = ((unsigned int)q[j + 4u] >> 4u) | ((((unsigned int)q[j] >> 6u) & 3u) << 4u);
    }
}

// Decode N_ELEMS contiguous K-elements starting at `k_start` from one cached super-block row `srow`.
// Caller invariant: `k_start` is a multiple of 8 (N_ELEMS == 8) or 16 (N_ELEMS == 16), so all
// decoded elements fall within the same sub-block scale/min.
template <int N_ELEMS, typename VecT>
__device__ __forceinline__ VecT decode_w_f16_vec(
    const unsigned char* srow,
    unsigned int k_start,
    unsigned int half_blk,
    unsigned int scheme_id,
    float w_d,
    float w_dm,
    unsigned int w_scales_h
) {
    VecT out;
    if (scheme_id == 0u) {
        unsigned int oi = half_blk + k_start;
        unsigned int j = oi >> 5u;
        unsigned int g = oi >> 6u;
        unsigned int hi = (oi >> 5u) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int sc, mn;
        gmma_get_scale_min_k4(srow + 4u, j, sc, mn);
        float dl = w_d * (float)sc;
        float ml = w_dm * (float)mn;
        const unsigned int* qp32 = reinterpret_cast<const unsigned int*>(srow + 16u + g * 32u + l0);
        #pragma unroll
        for (int t4 = 0; t4 < N_ELEMS / 4; ++t4) {
            unsigned int w = qp32[t4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (w >> (b * 8)) & 0xFFu;
                unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
                out[t4 * 4 + b] = (_Float16)(dl * (float)nib - ml);
            }
        }
    } else if (scheme_id == 1u) {
        unsigned int oi = half_blk + k_start;
        unsigned int j = oi >> 5u;
        unsigned int g = oi >> 6u;
        unsigned int hi_nib = (oi >> 5u) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int hbit = 1u << j;
        unsigned int sc, mn;
        gmma_get_scale_min_k4(srow + 4u, j, sc, mn);
        float dl = w_d * (float)sc;
        float ml = w_dm * (float)mn;
        const unsigned int* qp32 = reinterpret_cast<const unsigned int*>(srow + 48u + g * 32u + l0);
        const unsigned int* qhp32 = reinterpret_cast<const unsigned int*>(srow + 16u + l0);
        #pragma unroll
        for (int t4 = 0; t4 < N_ELEMS / 4; ++t4) {
            unsigned int w = qp32[t4];
            unsigned int hw = qhp32[t4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (w >> (b * 8)) & 0xFFu;
                unsigned int qh = (hw >> (b * 8)) & 0xFFu;
                unsigned int lo = hi_nib ? (q >> 4u) : (q & 0x0Fu);
                unsigned int hb = (qh & hbit) ? 16u : 0u;
                out[t4 * 4 + b] = (_Float16)(dl * (float)(lo + hb) - ml);
            }
        }
    } else if (scheme_id == 2u) {
        unsigned int oi = half_blk + k_start;
        unsigned int h = oi >> 7u;
        unsigned int qtr = (oi >> 5u) & 3u;
        unsigned int l0 = oi & 31u;
        unsigned int is = l0 >> 4u;
        float ds = w_d * (float)(signed char)srow[192u + h * 8u + is + qtr * 2u];
        const unsigned int* qlp32 =
            reinterpret_cast<const unsigned int*>(srow + h * 64u + (qtr & 1u) * 32u + l0);
        const unsigned int* qhp32 =
            reinterpret_cast<const unsigned int*>(srow + 128u + h * 32u + l0);
        unsigned int ql_hi = (qtr >> 1u) & 1u;
        unsigned int qh_sh = qtr * 2u;
        #pragma unroll
        for (int t4 = 0; t4 < N_ELEMS / 4; ++t4) {
            unsigned int wl = qlp32[t4];
            unsigned int wh = qhp32[t4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int ql = (wl >> (b * 8)) & 0xFFu;
                unsigned int qh = (wh >> (b * 8)) & 0xFFu;
                unsigned int lo = ql_hi ? (ql >> 4u) : (ql & 0x0Fu);
                int v = (int)(lo | (((qh >> qh_sh) & 3u) << 4u)) - 32;
                out[t4 * 4 + b] = (_Float16)(ds * (float)v);
            }
        }
    } else if (scheme_id == 11u) {
        const unsigned char* blk = srow + (k_start >> 6u) * 36u;
        unsigned int sb = (k_start & 63u) >> 4u;
        float s = ue4m3_decode((unsigned int)blk[sb]);
        const unsigned int* qp32 = reinterpret_cast<const unsigned int*>(blk + 4u + sb * 8u);
        unsigned int w0 = qp32[0];
        unsigned int w1 = qp32[1];
        if (N_ELEMS == 8) {
            unsigned int hi_half = (k_start >> 3u) & 1u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q0 = (w0 >> (b * 8)) & 0xFFu;
                unsigned int q1 = (w1 >> (b * 8)) & 0xFFu;
                unsigned int n0 = hi_half ? (q0 >> 4u) : (q0 & 0x0Fu);
                unsigned int n1 = hi_half ? (q1 >> 4u) : (q1 & 0x0Fu);
                out[b] = (_Float16)(s * nvfp4_decode(n0));
                out[4 + b] = (_Float16)(s * nvfp4_decode(n1));
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q0 = (w0 >> (b * 8)) & 0xFFu;
                unsigned int q1 = (w1 >> (b * 8)) & 0xFFu;
                out[b] = (_Float16)(s * nvfp4_decode(q0 & 0x0Fu));
                out[4 + b] = (_Float16)(s * nvfp4_decode(q1 & 0x0Fu));
                out[8 + b] = (_Float16)(s * nvfp4_decode(q0 >> 4u));
                out[12 + b] = (_Float16)(s * nvfp4_decode(q1 >> 4u));
            }
        }
    } else if (scheme_id == 20u) {
        const unsigned char* blk = srow + (k_start >> 5u) * 34u;
        float d = bits_to_f16_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8u));
        const unsigned short* qp16 =
            reinterpret_cast<const unsigned short*>(blk + 2u + (k_start & 31u));
        #pragma unroll
        for (int t2 = 0; t2 < N_ELEMS / 2; ++t2) {
            unsigned short w = qp16[t2];
            out[t2 * 2] = (_Float16)(d * (float)(signed char)(w & 0xFFu));
            out[t2 * 2 + 1] = (_Float16)(d * (float)(signed char)((w >> 8u) & 0xFFu));
        }
    } else {
        unsigned int oi = half_blk + k_start;
        unsigned int ib = oi >> 5u;
        unsigned int sl_byte = (unsigned int)srow[4u + (ib >> 1u)];
        unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
        unsigned int hi_s = (w_scales_h >> (2u * ib)) & 0x03u;
        float dl = w_d * (float)((int)(lo | (hi_s << 4u)) - 32);
        unsigned int hi_nib = (oi >> 4u) & 1u;
        unsigned int l0 = oi & 15u;
        const unsigned int* qp32 = reinterpret_cast<const unsigned int*>(srow + 8u + ib * 16u + l0);
        #pragma unroll
        for (int t4 = 0; t4 < N_ELEMS / 4; ++t4) {
            unsigned int w = qp32[t4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned int q = (w >> (b * 8)) & 0xFFu;
                unsigned int nib = hi_nib ? (q >> 4u) : (q & 0x0Fu);
                out[t4 * 4 + b] = (_Float16)(dl * (float)iq4nl_decode(nib));
            }
        }
    }
    return out;
}

template <int N_THREADS>
__device__ __forceinline__ void load_w_tile(
    unsigned char (&s_w)[GMMA_BN][224],
    const unsigned char* w_bytes,
    unsigned long long e_w_row_base,
    unsigned int n0,
    unsigned int ncols,
    unsigned long long row_b,
    unsigned int kb,
    unsigned int scheme_id,
    unsigned int t
) {
    constexpr unsigned int N_WARPS = (unsigned int)(N_THREADS / 32);
    constexpr unsigned int ROW_ITERS = 64u / N_WARPS;
    if (scheme_id == 11u) {
        constexpr unsigned int NV_STRIDE = (unsigned int)(N_THREADS >> 4);
        constexpr unsigned int NV_ITERS = 64u / NV_STRIDE;
        unsigned int r0 = t >> 4u;
        unsigned int c = t & 15u;
        #pragma unroll
        for (unsigned int s = 0u; s < NV_ITERS; ++s) {
            unsigned int brow = s * NV_STRIDE + r0;
            if (brow < ncols) {
                unsigned long long row_off = (e_w_row_base + (unsigned long long)(n0 + brow)) * row_b;
                const unsigned int* src32 = reinterpret_cast<const unsigned int*>(
                    w_bytes + row_off + (unsigned long long)kb * 72ull
                );
                unsigned int* dst32 = reinterpret_cast<unsigned int*>(&s_w[brow][0]);
                dst32[c] = src32[c];
                if (c < 2u) {
                    dst32[16u + c] = src32[16u + c];
                }
            }
        }
    } else if (scheme_id == 20u) {
        unsigned int warp = t >> 5u;
        unsigned int lane = t & 31u;
        #pragma unroll
        for (unsigned int s = 0u; s < ROW_ITERS; ++s) {
            unsigned int brow = s * N_WARPS + warp;
            if (brow < ncols) {
                unsigned long long row_off = (e_w_row_base + (unsigned long long)(n0 + brow)) * row_b;
                const unsigned short* src16 = reinterpret_cast<const unsigned short*>(
                    w_bytes + row_off + (unsigned long long)kb * 136ull
                );
                unsigned short* dst16 = reinterpret_cast<unsigned short*>(&s_w[brow][0]);
                dst16[lane] = src16[lane];
                dst16[32u + lane] = src16[32u + lane];
                if (lane < 4u) {
                    dst16[64u + lane] = src16[64u + lane];
                }
            }
        }
    } else if ((kb & 1u) == 0u) {
        unsigned int warp = t >> 5u;
        unsigned int lane = t & 31u;
        unsigned long long blk_b = (scheme_id == 0u) ? 144ull
            : (scheme_id == 1u) ? 176ull
            : (scheme_id == 2u) ? 210ull : 136ull;
        #pragma unroll
        for (unsigned int s = 0u; s < ROW_ITERS; ++s) {
            unsigned int brow = s * N_WARPS + warp;
            if (brow < ncols) {
                unsigned long long row_off = (e_w_row_base + (unsigned long long)(n0 + brow)) * row_b;
                const unsigned char* src =
                    w_bytes + row_off + (unsigned long long)(kb >> 1u) * blk_b;
                if (scheme_id == 2u) {
                    const unsigned short* src16 = reinterpret_cast<const unsigned short*>(src);
                    unsigned short* dst16 = reinterpret_cast<unsigned short*>(&s_w[brow][0]);
                    dst16[lane] = src16[lane];
                    dst16[32u + lane] = src16[32u + lane];
                    dst16[64u + lane] = src16[64u + lane];
                    if (lane < 9u) {
                        dst16[96u + lane] = src16[96u + lane];
                    }
                } else {
                    const unsigned int* src32 = reinterpret_cast<const unsigned int*>(src);
                    unsigned int* dst32 = reinterpret_cast<unsigned int*>(&s_w[brow][0]);
                    dst32[lane] = src32[lane];
                    unsigned int tail = (scheme_id == 1u) ? 12u : (scheme_id == 0u) ? 4u : 2u;
                    if (lane < tail) {
                        dst32[32u + lane] = src32[32u + lane];
                    }
                }
            }
        }
    }
}

template <int BM_ROWS, int N_THREADS, bool IS_GROUPED>
__device__ __forceinline__ void gguf_wmma_tile_run(
    float* arena,
    unsigned long long x_f32_off,
    const unsigned char* w_bytes,
    unsigned long long e_w_row_base,
    unsigned long long out_f32_off,
    const unsigned int* plan_perm,
    unsigned int base,
    unsigned int end,
    unsigned int n0,
    unsigned int K,
    unsigned int N,
    unsigned int scheme_id,
    unsigned int x_row_div
) {
#if defined(__gfx1200__) || defined(__gfx1201__) \
    || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    constexpr int N_M_WARPS = N_THREADS / 128;
    constexpr int MT = BM_ROWS / (N_M_WARPS * 16);
    constexpr int A_ITERS = (BM_ROWS * 32) / N_THREADS;

    __shared__ __attribute__((aligned(16))) _Float16 s_a[BM_ROWS][GMMA_BK + GMMA_PAD];
    __shared__ __attribute__((aligned(16))) unsigned char s_w[GMMA_BN][224];

    unsigned int t = threadIdx.x;
    unsigned int warp = t >> 5u;
    unsigned int lane = t & 31u;
    unsigned int mw = warp >> 2u;
    unsigned int nw = warp & 3u;
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    unsigned long long row_b;
    if (scheme_id == 0u) {
        row_b = (unsigned long long)(K / 256u) * 144ull;
    } else if (scheme_id == 1u) {
        row_b = (unsigned long long)(K / 256u) * 176ull;
    } else if (scheme_id == 2u) {
        row_b = (unsigned long long)(K / 256u) * 210ull;
    } else if (scheme_id == 11u) {
        row_b = (unsigned long long)(K / 64u) * 36ull;
    } else if (scheme_id == 20u) {
        row_b = (unsigned long long)(K / 32u) * 34ull;
    } else {
        row_b = (unsigned long long)(K / 256u) * 136ull;
    }

    wmma_float8 acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt] = wmma_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    unsigned int ncols = N - n0;
    unsigned int ksteps = K / GMMA_BK;
    bool m_active = (base + mw * (unsigned int)(MT * 16)) < end;
    bool x_aligned = ((x_f32_off & 3ull) == 0ull);
    unsigned int bn = nw * 16u + r16;
    float w_d = 0.0f;
    float w_dm = 0.0f;
    unsigned int w_scales_h = 0u;

    for (unsigned int kb = 0u; kb < ksteps; ++kb) {
        load_w_tile<N_THREADS>(s_w, w_bytes, e_w_row_base, n0, ncols, row_b, kb, scheme_id, t);

        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            unsigned int idx = t + (unsigned int)(j * N_THREADS);
            unsigned int arow = idx >> 5u;
            unsigned int chunk = idx & 31u;
            unsigned int slot = base + arow;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (slot < end) {
                unsigned int pair = IS_GROUPED ? plan_perm[slot] : slot;
                unsigned int xrow = (IS_GROUPED && x_row_div > 1u) ? (pair / x_row_div) : pair;
                const float* xp = arena + x_f32_off
                    + (unsigned long long)xrow * (unsigned long long)K
                    + (unsigned long long)kb * 128ull
                    + (unsigned long long)(chunk * 4u);
                if (x_aligned) {
                    float4 xv = *reinterpret_cast<const float4*>(xp);
                    v0 = xv.x;
                    v1 = xv.y;
                    v2 = xv.z;
                    v3 = xv.w;
                } else {
                    v0 = xp[0];
                    v1 = xp[1];
                    v2 = xp[2];
                    v3 = xp[3];
                }
            }
            unsigned int c0 = chunk * 4u;
            s_a[arow][c0 + 0u] = (_Float16)v0;
            s_a[arow][c0 + 1u] = (_Float16)v1;
            s_a[arow][c0 + 2u] = (_Float16)v2;
            s_a[arow][c0 + 3u] = (_Float16)v3;
        }

        __syncthreads();

        if (m_active) {
            unsigned int half_blk = (kb & 1u) * 128u;
            if (bn < ncols && half_blk == 0u) {
                const unsigned char* srow = &s_w[bn][0];
                if (scheme_id == 0u || scheme_id == 1u) {
                    w_d = bits_to_f16_f32((unsigned short)srow[0] | ((unsigned short)srow[1] << 8u));
                    w_dm = bits_to_f16_f32((unsigned short)srow[2] | ((unsigned short)srow[3] << 8u));
                } else if (scheme_id == 2u) {
                    w_d = bits_to_f16_f32((unsigned short)srow[208] | ((unsigned short)srow[209] << 8u));
                } else if (scheme_id == 7u) {
                    w_d = bits_to_f16_f32((unsigned short)srow[0] | ((unsigned short)srow[1] << 8u));
                    w_scales_h = (unsigned int)srow[2] | ((unsigned int)srow[3] << 8u);
                }
            }
            #pragma unroll
            for (unsigned int kk = 0u; kk < GMMA_BK; kk += 16u) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                wmma_half8 b_frag = {0, 0, 0, 0, 0, 0, 0, 0};
                if (bn < ncols) {
                    b_frag = decode_w_f16_vec<8, wmma_half8>(
                        &s_w[bn][0], kk + parity * 8u, half_blk, scheme_id, w_d, w_dm, w_scales_h
                    );
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if ((base + mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u) < end) {
                        unsigned int rm = mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + r16;
                        wmma_half8 a_frag = *reinterpret_cast<const wmma_half8*>(
                            &s_a[rm][kk + parity * 8u]
                        );
                        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc[mt]);
                    }
                }
#else
                wmma_half16 b_frag = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                if (bn < ncols) {
                    b_frag = decode_w_f16_vec<16, wmma_half16>(
                        &s_w[bn][0], kk, half_blk, scheme_id, w_d, w_dm, w_scales_h
                    );
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if ((base + mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u) < end) {
                        unsigned int rm = mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + r16;
                        wmma_half8 a0 = *reinterpret_cast<const wmma_half8*>(&s_a[rm][kk]);
                        wmma_half8 a1 = *reinterpret_cast<const wmma_half8*>(&s_a[rm][kk + 8u]);
                        wmma_half16 a_frag = __builtin_shufflevector(
                            a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
                        );
                        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc[mt]);
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    if (!m_active) return;
    unsigned int cn = n0 + nw * 16u + r16;
    if (cn >= N) return;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            unsigned int local_m = parity * 8u + (unsigned int)e;
#else
            unsigned int local_m = parity + (unsigned int)(e * 2);
#endif
            unsigned int slot = base + mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + local_m;
            if (slot < end) {
                unsigned int pair = IS_GROUPED ? plan_perm[slot] : slot;
                arena[out_f32_off + (unsigned long long)pair * (unsigned long long)N + (unsigned long long)cn] =
                    acc[mt][e];
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128) gguf_grouped_wmma_f16(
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
    gguf_wmma_tile_run<32, 128, true>(
        arena,
        x_f32_off,
        w_bytes,
        e_w_row_base,
        out_f32_off,
        plan_perm,
        base,
        end,
        n0,
        K,
        N,
        scheme_id,
        x_row_div
    );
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
    gguf_wmma_tile_run<128, 256, false>(
        arena,
        x_f32_off,
        w_bytes,
        0ull,
        out_f32_off,
        nullptr,
        base,
        end,
        n0,
        K,
        N,
        scheme_id,
        1u
    );
}
