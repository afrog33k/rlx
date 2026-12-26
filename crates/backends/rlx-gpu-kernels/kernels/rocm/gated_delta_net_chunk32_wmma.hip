// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Chunk-32 WY-parallel Wave32 WMMA GatedDeltaNet forward for AMD RDNA3 (gfx11*) and RDNA4 (gfx12*).
// Matches `gated_delta_net_chunk32_prep` / `gated_delta_net_chunk32_recur` (Metal) for n == 128,
// seq >= 32, !gate_per_channel, !save_checkpoints, supporting both contiguous and strided V rows.

typedef _Float16 gdn_half8 __attribute__((ext_vector_type(8)));
typedef _Float16 gdn_half16 __attribute__((ext_vector_type(16)));
typedef float gdn_float8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned int gdn_wmma_row(unsigned int parity, int e) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return parity * 8u + (unsigned int)e;
#else
    return parity + (unsigned int)(e * 2);
#endif
}

// Compute D[16x16] = A[16x16] @ B[16x16]^T + C[16x16] using one Wave32.
// Caller invariant: `a_base` and `b_base` rows are aligned to 8 _Float16 elements (16 bytes).
__device__ __forceinline__ gdn_float8 gdn_wmma_16x16x16(
    const _Float16* a_base,
    unsigned int a_stride,
    const _Float16* b_base,
    unsigned int b_stride,
    unsigned int r16,
    unsigned int parity,
    gdn_float8 acc
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    gdn_half8 a_frag = *reinterpret_cast<const gdn_half8*>(a_base + r16 * a_stride + parity * 8u);
    gdn_half8 b_frag = *reinterpret_cast<const gdn_half8*>(b_base + r16 * b_stride + parity * 8u);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    const _Float16* ar = a_base + r16 * a_stride;
    const _Float16* br = b_base + r16 * b_stride;
    gdn_half8 a0 = *reinterpret_cast<const gdn_half8*>(ar);
    gdn_half8 a1 = *reinterpret_cast<const gdn_half8*>(ar + 8u);
    gdn_half8 b0 = *reinterpret_cast<const gdn_half8*>(br);
    gdn_half8 b1 = *reinterpret_cast<const gdn_half8*>(br + 8u);
    gdn_half16 a_frag = __builtin_shufflevector(
        a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    gdn_half16 b_frag = __builtin_shufflevector(
        b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#else
    (void)a_base; (void)a_stride; (void)b_base; (void)b_stride; (void)r16; (void)parity;
    return acc;
#endif
}

__device__ __forceinline__ float gdn_clamp_exp(float x) {
    return __expf(fminf(fmaxf(x, -88.0f), 88.0f));
}

#define GDN_C32 32u
#define GDN_N128 128u
#define GDN_PAD40 40u
#define GDN_PAD136 136u

extern "C" __global__ void __launch_bounds__(128) gdn_chunk32_wmma_prep(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long w_scr_off,
    unsigned long long u_scr_off,
    unsigned long long m_scr_off,
    unsigned long long g_scr_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int v_row_stride
) {
    __shared__ __attribute__((aligned(16))) _Float16 K_tile[GDN_C32 * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) _Float16 Q_tile[GDN_C32 * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) _Float16 T_h[GDN_C32 * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) float A_sh[GDN_C32 * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) float T_sh[GDN_C32 * GDN_PAD40];
    __shared__ float G_sh[GDN_C32];
    __shared__ float ExpG_sh[GDN_C32];
    __shared__ float beta_sh[GDN_C32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int mw = warp >> 1u;
    unsigned int nw = warp & 1u;
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    unsigned int ci = blockIdx.x;
    unsigned int hi = blockIdx.y;
    unsigned int bi = blockIdx.z;
    if (bi >= batch || hi >= heads || ci * GDN_C32 >= seq) return;

    unsigned int t0 = ci * GDN_C32;
    unsigned int L = seq - t0;
    if (L > GDN_C32) L = GDN_C32;
    unsigned int num_chunks = (seq + GDN_C32 - 1u) / GDN_C32;
    unsigned int hs_n = heads * GDN_N128;
    unsigned int v_stride = (v_row_stride != 0u) ? v_row_stride : hs_n;

    if (warp == 0u) {
        unsigned long long gb_base =
            ((unsigned long long)bi * seq + t0) * heads + hi;
        float gt = (lane < L) ? arena[g_off + gb_base + (unsigned long long)lane * heads] : 0.0f;
        float bt = (lane < L) ? arena[beta_off + gb_base + (unsigned long long)lane * heads] : 0.0f;
        float gsum = gt;
        #pragma unroll
        for (unsigned int off = 1u; off < 32u; off <<= 1u) {
            float up = __shfl_up(gsum, off, 32);
            if (lane >= off) gsum += up;
        }
        G_sh[lane] = gsum;
        ExpG_sh[lane] = (lane < L) ? gdn_clamp_exp(gsum) : 1.0f;
        beta_sh[lane] = bt;
        if (lane < L) {
            scratch[g_scr_off + (unsigned long long)(bi * heads + hi) * seq + (t0 + lane)] = gsum;
        }
    }
    __syncthreads();

    unsigned long long bh_qkv =
        (unsigned long long)bi * seq * hs_n + (unsigned long long)t0 * hs_n + hi * GDN_N128;

    gdn_float8 kk = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    gdn_float8 qk = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int d0 = 0u; d0 < GDN_N128; d0 += 32u) {
        // 128 threads load [32 rows x 32 cols]: each thread loads 8 elements across rows (strided 4 threads per row or 16x2).
        #pragma unroll
        for (unsigned int it = 0u; it < 8u; ++it) {
            unsigned int idx = tid + it * 128u;
            unsigned int rr = idx >> 5u;
            unsigned int dl = idx & 31u;
            if (rr < L) {
                unsigned long long qoff = bh_qkv + (unsigned long long)rr * hs_n + d0 + dl;
                K_tile[rr * GDN_PAD40 + dl] = (_Float16)arena[k_off + qoff];
                Q_tile[rr * GDN_PAD40 + dl] = (_Float16)arena[q_off + qoff];
            } else {
                K_tile[rr * GDN_PAD40 + dl] = (_Float16)0.0f;
                Q_tile[rr * GDN_PAD40 + dl] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kd = 0u; kd < 32u; kd += 16u) {
            const _Float16* k_a = K_tile + mw * 16u * GDN_PAD40 + kd;
            const _Float16* q_a = Q_tile + mw * 16u * GDN_PAD40 + kd;
            const _Float16* k_b = K_tile + nw * 16u * GDN_PAD40 + kd;
            kk = gdn_wmma_16x16x16(k_a, GDN_PAD40, k_b, GDN_PAD40, r16, parity, kk);
            qk = gdn_wmma_16x16x16(q_a, GDN_PAD40, k_b, GDN_PAD40, r16, parity, qk);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned int row = mw * 16u + gdn_wmma_row(parity, e);
        unsigned int col = nw * 16u + r16;
        A_sh[row * GDN_PAD40 + col] = kk[e];
        T_sh[row * GDN_PAD40 + col] = qk[e];
    }
    __syncthreads();

    unsigned long long m_base =
        m_scr_off + ((unsigned long long)(bi * heads + hi) * num_chunks + ci) * 1024ull;
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 5u;
        unsigned int c = idx & 31u;
        float val = (c <= r && r < L)
            ? gdn_clamp_exp(G_sh[r] - G_sh[c]) * T_sh[r * GDN_PAD40 + c]
            : 0.0f;
        scratch[m_base + idx] = val;
        float a = (c < r && r < L)
            ? beta_sh[r] * gdn_clamp_exp(G_sh[r] - G_sh[c]) * A_sh[r * GDN_PAD40 + c]
            : 0.0f;
        A_sh[r * GDN_PAD40 + c] = a;
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 5u;
        unsigned int c = idx & 31u;
        T_sh[r * GDN_PAD40 + c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (unsigned int i = 1u; i < L; ++i) {
        if (warp == 0u && lane < i) {
            float sum = 0.0f;
            for (unsigned int r = lane; r < i; ++r) {
                sum = fmaf(-A_sh[i * GDN_PAD40 + r], T_sh[r * GDN_PAD40 + lane], sum);
            }
            T_sh[i * GDN_PAD40 + lane] = sum;
        }
        __syncthreads();
    }

    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 5u;
        unsigned int c = idx & 31u;
        T_h[r * GDN_PAD40 + c] = (_Float16)T_sh[r * GDN_PAD40 + c];
    }
    __syncthreads();

    unsigned long long wu_bh = ((unsigned long long)(bi * heads + hi) * seq + t0) * GDN_N128;
    unsigned long long bh_v =
        (unsigned long long)bi * seq * v_stride + (unsigned long long)t0 * v_stride + hi * GDN_N128;

    for (unsigned int d0 = 0u; d0 < GDN_N128; d0 += 32u) {
        // Load TRANSPOSED into K_tile[dl][rr] & Q_tile[dl][rr] so T_h @ scaled_K/V = T_h @ K_tile^T.
        #pragma unroll
        for (unsigned int it = 0u; it < 8u; ++it) {
            unsigned int idx = tid + it * 128u;
            unsigned int rr = idx >> 5u;
            unsigned int dl = idx & 31u;
            if (rr < L) {
                float bt = beta_sh[rr];
                float eg = bt * ExpG_sh[rr];
                unsigned long long koff = bh_qkv + (unsigned long long)rr * hs_n + d0 + dl;
                unsigned long long voff = bh_v + (unsigned long long)rr * v_stride + d0 + dl;
                K_tile[dl * GDN_PAD40 + rr] = (_Float16)(arena[k_off + koff] * eg);
                Q_tile[dl * GDN_PAD40 + rr] = (_Float16)(arena[v_off + voff] * bt);
            } else {
                K_tile[dl * GDN_PAD40 + rr] = (_Float16)0.0f;
                Q_tile[dl * GDN_PAD40 + rr] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        gdn_float8 w_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        gdn_float8 u_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int kt = 0u; kt < GDN_C32; kt += 16u) {
            const _Float16* t_a = T_h + mw * 16u * GDN_PAD40 + kt;
            const _Float16* k_b = K_tile + nw * 16u * GDN_PAD40 + kt;
            const _Float16* v_b = Q_tile + nw * 16u * GDN_PAD40 + kt;
            w_acc = gdn_wmma_16x16x16(t_a, GDN_PAD40, k_b, GDN_PAD40, r16, parity, w_acc);
            u_acc = gdn_wmma_16x16x16(t_a, GDN_PAD40, v_b, GDN_PAD40, r16, parity, u_acc);
        }

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int row = mw * 16u + gdn_wmma_row(parity, e);
            if (row < L) {
                unsigned long long out_idx =
                    wu_bh + (unsigned long long)row * GDN_N128 + d0 + nw * 16u + r16;
                scratch[w_scr_off + out_idx] = w_acc[e];
                scratch[u_scr_off + out_idx] = u_acc[e];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(64) gdn_chunk32_wmma_recur(
    float* __restrict__ arena,
    const float* __restrict__ scratch,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned long long w_scr_off,
    unsigned long long u_scr_off,
    unsigned long long m_scr_off,
    unsigned long long g_scr_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int use_carry
) {
    union SharedStage {
        struct {
            __attribute__((aligned(16))) _Float16 Mat_sh[GDN_C32 * GDN_PAD136];
            __attribute__((aligned(16))) _Float16 S_h[16u * GDN_PAD136];
        } wq;
        __attribute__((aligned(16))) _Float16 K_col_sh[GDN_N128 * GDN_PAD40];
    };
    __shared__ SharedStage u_sh;
    __shared__ __attribute__((aligned(16))) _Float16 M_sh[GDN_C32 * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) _Float16 V_col_sh[16u * GDN_PAD40];
    __shared__ __attribute__((aligned(16))) float U_sh[GDN_C32 * 16u];
    __shared__ float G_sh[GDN_C32];
    __shared__ float ExpG_sh[GDN_C32];
    __shared__ float ExpDiff_sh[GDN_C32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u; // 0..1
    unsigned int lane = tid & 31u;
    unsigned int r16 = lane & 15u;
    unsigned int parity = lane >> 4u;

    unsigned int tile_x = blockIdx.x; // 0..7
    unsigned int hi = blockIdx.y;
    unsigned int bi = blockIdx.z;
    if (bi >= batch || hi >= heads || tile_x >= 8u) return;

    unsigned int tile_col = tile_x * 16u;
    unsigned int hs_n = heads * GDN_N128;
    unsigned int num_chunks = (seq + GDN_C32 - 1u) / GDN_C32;
    float scale = rsqrtf((float)GDN_N128);

    float* s_mat = arena + state_off + (unsigned long long)(bi * heads + hi) * GDN_N128 * GDN_N128;
    gdn_float8 S_reg[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        if (use_carry != 0u) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int row = warp * 64u + (unsigned int)d * 16u + gdn_wmma_row(parity, e);
                S_reg[d][e] = s_mat[(unsigned long long)row * GDN_N128 + tile_col + r16];
            }
        } else {
            S_reg[d] = gdn_float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (unsigned int ci = 0u; ci < num_chunks; ++ci) {
        unsigned int t0 = ci * GDN_C32;
        unsigned int L = seq - t0;
        if (L > GDN_C32) L = GDN_C32;
        unsigned long long bh_g = (unsigned long long)(bi * heads + hi) * seq + t0;
        unsigned long long bh_qkv =
            (unsigned long long)bi * seq * hs_n + (unsigned long long)t0 * hs_n + hi * GDN_N128;
        unsigned long long wu_base = bh_g * GDN_N128;
        unsigned long long m_base =
            m_scr_off + ((unsigned long long)(bi * heads + hi) * num_chunks + ci) * 1024ull;

        if (tid < L) {
            G_sh[tid] = scratch[g_scr_off + bh_g + tid];
        } else if (tid < GDN_C32) {
            G_sh[tid] = 0.0f;
        }
        __syncthreads();
        float g_end = G_sh[L - 1u];
        if (tid < L) {
            float gv = G_sh[tid];
            ExpG_sh[tid] = gdn_clamp_exp(gv);
            ExpDiff_sh[tid] = gdn_clamp_exp(g_end - gv);
        }

        // Load U_sh[32][16] (512 elems / 64 threads = 8 iters)
        #pragma unroll
        for (unsigned int it = 0u; it < 8u; ++it) {
            unsigned int idx = tid + it * 64u;
            unsigned int r = idx >> 4u;
            unsigned int c = idx & 15u;
            U_sh[idx] = (r < L)
                ? scratch[u_scr_off + wu_base + (unsigned long long)r * GDN_N128 + tile_col + c]
                : 0.0f;
        }
        // Load M_sh[32][40] (1024 elems / 64 = 16 iters)
        #pragma unroll
        for (unsigned int it = 0u; it < 16u; ++it) {
            unsigned int idx = tid + it * 64u;
            unsigned int r = idx >> 5u;
            unsigned int c = idx & 31u;
            M_sh[r * GDN_PAD40 + c] = (_Float16)scratch[m_base + idx];
        }
        // Load W into Mat_sh[32][136] (4096 elems / 64 = 64 iters)
        for (unsigned int idx = tid; idx < GDN_C32 * GDN_N128; idx += 64u) {
            unsigned int r = idx >> 7u;
            unsigned int d = idx & 127u;
            u_sh.wq.Mat_sh[r * GDN_PAD136 + d] = (r < L)
                ? (_Float16)scratch[w_scr_off + wu_base + (unsigned long long)r * GDN_N128 + d]
                : (_Float16)0.0f;
        }
        // Stage S_reg[4] transposed into S_h[col][d]
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int row_d = warp * 64u + (unsigned int)d * 16u + gdn_wmma_row(parity, e);
                u_sh.wq.S_h[r16 * GDN_PAD136 + row_d] = (_Float16)S_reg[d][e];
            }
        }
        __syncthreads();

        // V_new = U - W @ S  (warp 0 -> t=0..15, warp 1 -> t=16..31)
        gdn_float8 ws = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int kd = 0u; kd < GDN_N128; kd += 16u) {
            const _Float16* w_a = u_sh.wq.Mat_sh + warp * 16u * GDN_PAD136 + kd;
            const _Float16* s_b = u_sh.wq.S_h + kd;
            ws = gdn_wmma_16x16x16(w_a, GDN_PAD136, s_b, GDN_PAD136, r16, parity, ws);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int rt = warp * 16u + gdn_wmma_row(parity, e);
            float vnew = (rt < L) ? (U_sh[rt * 16u + r16] - ws[e]) : 0.0f;
            V_col_sh[r16 * GDN_PAD40 + rt] = (_Float16)vnew;
        }
        __syncthreads();

        // Load Q * ExpG into Mat_sh[32][136]
        for (unsigned int idx = tid; idx < GDN_C32 * GDN_N128; idx += 64u) {
            unsigned int r = idx >> 7u;
            unsigned int d = idx & 127u;
            u_sh.wq.Mat_sh[r * GDN_PAD136 + d] = (r < L)
                ? (_Float16)(arena[q_off + bh_qkv + (unsigned long long)r * hs_n + d] * ExpG_sh[r])
                : (_Float16)0.0f;
        }
        __syncthreads();

        // Y = (Q_scaled @ S + M @ V_new) * scale
        gdn_float8 y_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int kd = 0u; kd < GDN_N128; kd += 16u) {
            const _Float16* q_a = u_sh.wq.Mat_sh + warp * 16u * GDN_PAD136 + kd;
            const _Float16* s_b = u_sh.wq.S_h + kd;
            y_acc = gdn_wmma_16x16x16(q_a, GDN_PAD136, s_b, GDN_PAD136, r16, parity, y_acc);
        }
        #pragma unroll
        for (unsigned int kt = 0u; kt < GDN_C32; kt += 16u) {
            const _Float16* m_a = M_sh + warp * 16u * GDN_PAD40 + kt;
            const _Float16* v_b = V_col_sh + kt;
            y_acc = gdn_wmma_16x16x16(m_a, GDN_PAD40, v_b, GDN_PAD40, r16, parity, y_acc);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int rt = warp * 16u + gdn_wmma_row(parity, e);
            if (rt < L) {
                arena[dst_off + bh_qkv + (unsigned long long)rt * hs_n + tile_col + r16] =
                    y_acc[e] * scale;
            }
        }
        __syncthreads();

        // Load K * ExpDiff transposed into K_col_sh[128][40]
        for (unsigned int idx = tid; idx < GDN_C32 * GDN_N128; idx += 64u) {
            unsigned int r = idx >> 7u;
            unsigned int d = idx & 127u;
            u_sh.K_col_sh[d * GDN_PAD40 + r] = (r < L)
                ? (_Float16)(arena[k_off + bh_qkv + (unsigned long long)r * hs_n + d] * ExpDiff_sh[r])
                : (_Float16)0.0f;
        }
        __syncthreads();

        // S = decay * S + K_scaled^T @ V_new
        float decay = ExpG_sh[L - 1u];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                S_reg[d][e] *= decay;
            }
            #pragma unroll
            for (unsigned int tk = 0u; tk < GDN_C32; tk += 16u) {
                const _Float16* k_a = u_sh.K_col_sh + (warp * 64u + (unsigned int)d * 16u) * GDN_PAD40 + tk;
                const _Float16* v_b = V_col_sh + tk;
                S_reg[d] = gdn_wmma_16x16x16(k_a, GDN_PAD40, v_b, GDN_PAD40, r16, parity, S_reg[d]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int row = warp * 64u + (unsigned int)d * 16u + gdn_wmma_row(parity, e);
            s_mat[(unsigned long long)row * GDN_N128 + tile_col + r16] = S_reg[d][e];
        }
    }
}
