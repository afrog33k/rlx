// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
// Capture-safe Tensor Core grouped MoE GGUF GEMM (`mma.sync.m16n8k16`, compute_80+).
// Supports Q4_K (0, K%256==0), Q5_K (1, K%256==0), Q6_K (2, K%256==0),
// IQ4_XS (7, K%256==0), NVFP4 (11, K%128==0), Q8_0 (20, K%128==0).

#include <cuda_fp16.h>

__device__ __forceinline__ float nvfp4_decode(unsigned int nib) {
    unsigned int mag = nib & 7u;
    unsigned int e = mag >> 1;
    unsigned int m = mag & 1u;
    unsigned int bits = (e == 0u) ? (m ? 0x3f000000u : 0u) : (((126u + e) << 23) | (m << 22));
    bits |= (nib & 8u) << 28;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue4m3_decode(unsigned int b) {
    if (b == 127u) return 0.0f;
    unsigned int u = b & 0x7Fu;
    unsigned int e = u >> 3;
    unsigned int m = u & 7u;
    if (e == 0u) return (float)m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ int iq4nl_decode(unsigned int nib) {
    unsigned int q = nib >> 2;
    unsigned int w = (q == 0u) ? 0xBFAD9881u : (q == 1u) ? 0xF6EADDCFu : (q == 2u) ? 0x26190D01u : 0x71594535u;
    return (int)(signed char)((w >> ((nib & 3u) << 3)) & 0xFFu);
}

#define GMMA_BM 64u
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
    unsigned int bm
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
        float ef = arena[idx_f32_off + (unsigned long long)i];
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
        float ef = arena[idx_f32_off + (unsigned long long)i];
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

__device__ __forceinline__ unsigned int load_pack_h2_pair(
    const unsigned char* srow,
    unsigned int kk,
    unsigned int kc,
    unsigned int half_blk,
    unsigned int scheme_id
) {
    unsigned int k0 = kk + kc;
    __half h0, h1;
    if (scheme_id == 0u) {
        // Q4_K: 256 elems / 144 B in srow[0..144]. `half_blk` is 0 or 128.
        unsigned int oi = half_blk + k0;
        unsigned short raw_d = (unsigned short)srow[0] | ((unsigned short)srow[1] << 8);
        unsigned short raw_dm = (unsigned short)srow[2] | ((unsigned short)srow[3] << 8);
        float d = __half2float(__ushort_as_half(raw_d));
        float dm = __half2float(__ushort_as_half(raw_dm));
        unsigned int j = oi >> 5;
        unsigned int g = oi >> 6;
        unsigned int hi = (oi >> 5) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int sc, mn;
        gmma_get_scale_min_k4(srow + 4u, j, sc, mn);
        float dl = d * (float)sc;
        float ml = dm * (float)mn;
        unsigned int q0 = srow[16u + g * 32u + l0];
        unsigned int q1 = srow[16u + g * 32u + l0 + 1u];
        unsigned int nib0 = hi ? (q0 >> 4) : (q0 & 0x0Fu);
        unsigned int nib1 = hi ? (q1 >> 4) : (q1 & 0x0Fu);
        h0 = __float2half_rn(dl * (float)nib0 - ml);
        h1 = __float2half_rn(dl * (float)nib1 - ml);
    } else if (scheme_id == 1u) {
        // Q5_K: 256 elems / 176 B in srow[0..176]. `half_blk` is 0 or 128.
        unsigned int oi = half_blk + k0;
        unsigned short raw_d = (unsigned short)srow[0] | ((unsigned short)srow[1] << 8);
        unsigned short raw_dm = (unsigned short)srow[2] | ((unsigned short)srow[3] << 8);
        float d = __half2float(__ushort_as_half(raw_d));
        float dm = __half2float(__ushort_as_half(raw_dm));
        unsigned int j = oi >> 5;
        unsigned int g = oi >> 6;
        unsigned int hi_nib = (oi >> 5) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int hbit = 1u << j;
        unsigned int sc, mn;
        gmma_get_scale_min_k4(srow + 4u, j, sc, mn);
        float dl = d * (float)sc;
        float ml = dm * (float)mn;
        unsigned int q0 = srow[48u + g * 32u + l0];
        unsigned int q1 = srow[48u + g * 32u + l0 + 1u];
        unsigned int lo0 = hi_nib ? (q0 >> 4) : (q0 & 0x0Fu);
        unsigned int lo1 = hi_nib ? (q1 >> 4) : (q1 & 0x0Fu);
        unsigned int hb0 = (srow[16u + l0] & hbit) ? 16u : 0u;
        unsigned int hb1 = (srow[16u + l0 + 1u] & hbit) ? 16u : 0u;
        h0 = __float2half_rn(dl * (float)(lo0 + hb0) - ml);
        h1 = __float2half_rn(dl * (float)(lo1 + hb1) - ml);
    } else if (scheme_id == 2u) {
        // Q6_K: 256 elems / 210 B in srow[0..210]. `half_blk` is 0 or 128.
        unsigned int oi = half_blk + k0;
        unsigned int h = oi >> 7;
        unsigned int qtr = (oi >> 5) & 3u;
        unsigned int l0 = oi & 31u;
        unsigned int is = l0 >> 4;
        unsigned short raw_d = (unsigned short)srow[208] | ((unsigned short)srow[209] << 8);
        float d = __half2float(__ushort_as_half(raw_d));
        float ds = d * (float)(signed char)srow[192u + h * 8u + is + qtr * 2u];
        unsigned int ql_base = h * 64u + (qtr & 1u) * 32u + l0;
        unsigned int qh_base = 128u + h * 32u + l0;
        unsigned int ql_hi = (qtr >> 1) & 1u;
        unsigned int qh_sh = qtr * 2u;
        unsigned int ql0 = srow[ql_base];
        unsigned int ql1 = srow[ql_base + 1u];
        unsigned int qh0 = srow[qh_base];
        unsigned int qh1 = srow[qh_base + 1u];
        unsigned int lo0 = ql_hi ? (ql0 >> 4) : (ql0 & 0x0Fu);
        unsigned int lo1 = ql_hi ? (ql1 >> 4) : (ql1 & 0x0Fu);
        int v0 = (int)(lo0 | (((qh0 >> qh_sh) & 3u) << 4u)) - 32;
        int v1 = (int)(lo1 | (((qh1 >> qh_sh) & 3u) << 4u)) - 32;
        h0 = __float2half_rn(ds * (float)v0);
        h1 = __float2half_rn(ds * (float)v1);
    } else if (scheme_id == 11u) {
        const unsigned char* blk = srow + (k0 >> 6) * 36u;
        unsigned int oi = k0 & 63u;
        unsigned int sb = oi >> 4;
        unsigned int hi = (oi >> 3) & 1u;
        unsigned int l0 = oi & 7u;
        float s = ue4m3_decode((unsigned int)blk[sb]);
        unsigned int q0 = blk[4u + sb * 8u + l0];
        unsigned int q1 = blk[4u + sb * 8u + l0 + 1u];
        unsigned int nib0 = hi ? (q0 >> 4) : (q0 & 0x0Fu);
        unsigned int nib1 = hi ? (q1 >> 4) : (q1 & 0x0Fu);
        h0 = __float2half_rn(s * nvfp4_decode(nib0));
        h1 = __float2half_rn(s * nvfp4_decode(nib1));
    } else if (scheme_id == 20u) {
        const unsigned char* blk = srow + (k0 >> 5) * 34u;
        unsigned short raw_d = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        float d = __half2float(__ushort_as_half(raw_d));
        unsigned int l0 = k0 & 31u;
        int q0 = (int)(signed char)blk[2u + l0];
        int q1 = (int)(signed char)blk[2u + l0 + 1u];
        h0 = __float2half_rn(d * (float)q0);
        h1 = __float2half_rn(d * (float)q1);
    } else {
        // IQ4_XS: 256 elems / 136 B in srow[0..136]. `half_blk` is 0 or 128.
        unsigned int oi = half_blk + k0;
        unsigned short raw_d = (unsigned short)srow[0] | ((unsigned short)srow[1] << 8);
        float d = __half2float(__ushort_as_half(raw_d));
        unsigned int scales_h = (unsigned int)srow[2] | ((unsigned int)srow[3] << 8);
        unsigned int ib = oi >> 5;
        unsigned int sl_byte = (unsigned int)srow[4u + (ib >> 1)];
        unsigned int lo = (sl_byte >> (4u * (ib & 1u))) & 0x0Fu;
        unsigned int hi_s = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * (float)((int)(lo | (hi_s << 4)) - 32);
        unsigned int hi_nib = (oi >> 4) & 1u;
        unsigned int l0 = oi & 15u;
        unsigned int q0 = srow[8u + ib * 16u + l0];
        unsigned int q1 = srow[8u + ib * 16u + l0 + 1u];
        unsigned int nib0 = hi_nib ? (q0 >> 4) : (q0 & 0x0Fu);
        unsigned int nib1 = hi_nib ? (q1 >> 4) : (q1 & 0x0Fu);
        h0 = __float2half_rn(dl * (float)iq4nl_decode(nib0));
        h1 = __float2half_rn(dl * (float)iq4nl_decode(nib1));
    }
    return ((unsigned int)__half_as_ushort(h0)) | ((unsigned int)__half_as_ushort(h1) << 16u);
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&acc)[4],
    const unsigned int (&a)[4],
    const unsigned int (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3])
    );
}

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
    if (scheme_id == 11u) {
        unsigned int r0 = t >> 4;
        unsigned int c = t & 15u;
        #pragma unroll
        for (unsigned int s = 0u; s < 4u; ++s) {
            unsigned int brow = s * 16u + r0;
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
        unsigned int warp = t >> 5;
        unsigned int lane = t & 31u;
        #pragma unroll
        for (unsigned int s = 0u; s < 8u; ++s) {
            unsigned int brow = s * 8u + warp;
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
        unsigned int warp = t >> 5;
        unsigned int lane = t & 31u;
        unsigned long long blk_b = (scheme_id == 0u) ? 144ull
            : (scheme_id == 1u) ? 176ull
            : (scheme_id == 2u) ? 210ull : 136ull;
        #pragma unroll
        for (unsigned int s = 0u; s < 8u; ++s) {
            unsigned int brow = s * 8u + warp;
            if (brow < ncols) {
                unsigned long long row_off = (e_w_row_base + (unsigned long long)(n0 + brow)) * row_b;
                const unsigned char* src =
                    w_bytes + row_off + (unsigned long long)(kb >> 1) * blk_b;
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

template <int BM_ROWS, bool IS_GROUPED>
__device__ __forceinline__ void gguf_mma_tile_run(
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
    unsigned int scheme_id
) {
    constexpr int MT = BM_ROWS / 32;
    constexpr int A_ITERS = BM_ROWS / 8;

    __shared__ __half s_a[BM_ROWS][GMMA_BK + GMMA_PAD];
    __shared__ unsigned char s_w[GMMA_BN][224];

    unsigned int t = threadIdx.x;
    unsigned int warp = t >> 5;
    unsigned int lane = t & 31u;
    unsigned int mw = warp >> 2;
    unsigned int nw = warp & 3u;
    unsigned int rr = lane >> 2;
    unsigned int kc = (lane & 3u) * 2u;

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

    float acc[MT][2][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
            acc[mt][tt][0] = 0.0f;
            acc[mt][tt][1] = 0.0f;
            acc[mt][tt][2] = 0.0f;
            acc[mt][tt][3] = 0.0f;
        }
    }

    unsigned int ncols = N - n0;
    unsigned int ksteps = K / GMMA_BK;
    bool m_active = (BM_ROWS > 32) || ((base + mw * 16u) < end);

    for (unsigned int kb = 0u; kb < ksteps; ++kb) {
        load_w_tile(s_w, w_bytes, e_w_row_base, n0, ncols, row_b, kb, scheme_id, t);

        // Load BM_ROWS x 128 f32 activations -> __half via float4 loads.
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            unsigned int idx = t + (unsigned int)j * 256u;
            unsigned int arow = idx >> 5;
            unsigned int chunk = idx & 31u;
            unsigned int slot = base + arow;
            float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (slot < end) {
                unsigned int pair = IS_GROUPED ? plan_perm[slot] : slot;
                fv = *reinterpret_cast<const float4*>(
                    arena + x_f32_off + (unsigned long long)pair * (unsigned long long)K + (unsigned long long)kb * 128ull + (unsigned long long)(chunk * 4u)
                );
            }
            unsigned int c0 = chunk * 4u;
            s_a[arow][c0 + 0u] = __float2half_rn(fv.x);
            s_a[arow][c0 + 1u] = __float2half_rn(fv.y);
            s_a[arow][c0 + 2u] = __float2half_rn(fv.z);
            s_a[arow][c0 + 3u] = __float2half_rn(fv.w);
        }

        __syncthreads();

        if (m_active) {
            unsigned int half_blk = (kb & 1u) * 128u;
            #pragma unroll
            for (unsigned int kk = 0u; kk < GMMA_BK; kk += 16u) {
                unsigned int b_frag[2][2];
                #pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
                    unsigned int bn = nw * 16u + (unsigned int)tt * 8u + rr;
                    if (bn < ncols) {
                        b_frag[tt][0] = load_pack_h2_pair(&s_w[bn][0], kk, kc, half_blk, scheme_id);
                        b_frag[tt][1] = load_pack_h2_pair(&s_w[bn][0], kk, kc + 8u, half_blk, scheme_id);
                    } else {
                        b_frag[tt][0] = 0u;
                        b_frag[tt][1] = 0u;
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    unsigned int r0 = mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + rr;
                    unsigned int r1 = r0 + 8u;
                    unsigned int a[4];
                    a[0] = ((unsigned int)__half_as_ushort(s_a[r0][kk + kc])) |
                           ((unsigned int)__half_as_ushort(s_a[r0][kk + kc + 1u]) << 16u);
                    a[1] = ((unsigned int)__half_as_ushort(s_a[r1][kk + kc])) |
                           ((unsigned int)__half_as_ushort(s_a[r1][kk + kc + 1u]) << 16u);
                    a[2] = ((unsigned int)__half_as_ushort(s_a[r0][kk + kc + 8u])) |
                           ((unsigned int)__half_as_ushort(s_a[r0][kk + kc + 9u]) << 16u);
                    a[3] = ((unsigned int)__half_as_ushort(s_a[r1][kk + kc + 8u])) |
                           ((unsigned int)__half_as_ushort(s_a[r1][kk + kc + 9u]) << 16u);
                    #pragma unroll
                    for (int tt = 0; tt < 2; ++tt) {
                        if (nw * 16u + (unsigned int)tt * 8u < ncols) {
                            mma_m16n8k16(acc[mt][tt], a, b_frag[tt]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!m_active) return;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        unsigned int slot0 = base + mw * (unsigned int)(MT * 16) + (unsigned int)mt * 16u + rr;
        unsigned int slot1 = slot0 + 8u;
        bool ok0 = slot0 < end;
        bool ok1 = slot1 < end;
        unsigned int pair0 = ok0 ? (IS_GROUPED ? plan_perm[slot0] : slot0) : 0u;
        unsigned int pair1 = ok1 ? (IS_GROUPED ? plan_perm[slot1] : slot1) : 0u;
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
            unsigned int cn = n0 + nw * 16u + (unsigned int)tt * 8u + kc;
            if (ok0 && cn < N) {
                arena[out_f32_off + (unsigned long long)pair0 * (unsigned long long)N + (unsigned long long)cn] = acc[mt][tt][0];
            }
            if (ok0 && cn + 1u < N) {
                arena[out_f32_off + (unsigned long long)pair0 * (unsigned long long)N + (unsigned long long)(cn + 1u)] = acc[mt][tt][1];
            }
            if (ok1 && cn < N) {
                arena[out_f32_off + (unsigned long long)pair1 * (unsigned long long)N + (unsigned long long)cn] = acc[mt][tt][2];
            }
            if (ok1 && cn + 1u < N) {
                arena[out_f32_off + (unsigned long long)pair1 * (unsigned long long)N + (unsigned long long)(cn + 1u)] = acc[mt][tt][3];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) gguf_grouped_mma_f16(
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
    unsigned int nt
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
    gguf_mma_tile_run<32, true>(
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
        scheme_id
    );
}

extern "C" __global__ void __launch_bounds__(256) gguf_dense_mma_f16(
    float* arena,
    unsigned long long x_f32_off,
    unsigned long long w_byte_off,
    unsigned long long out_f32_off,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    unsigned int scheme_id
) {
    unsigned int n0 = blockIdx.x * GMMA_BN;
    unsigned int base = blockIdx.y * GMMA_BM;
    if (n0 >= N || base >= M) return;
    unsigned int end = base + GMMA_BM;
    if (end > M) end = M;

    const unsigned char* w_bytes = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    gguf_mma_tile_run<64, false>(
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
        scheme_id
    );
}
