// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Gated Delta Net linear-attention recurrence.
//
// Each CTA owns a tile of columns j in [0, n) for one (batch, head), keeping
// the column `s_col[0..n-1]` in registers across timesteps while loading
// 8-token chunks of `k` and `q` cooperatively into LDS. Columns are strictly
// independent across the entire recurrence, so different column tiles share
// zero state and `tiles_per_head = gridDim.x / (batch * heads)` scales across
// columns share zero state and `tiles_per_head = gridDim.x / (batch * heads)`
// scales across CUs without changing kernel signatures.

#define GDN_MAX_N 128u
#define GDN_T_CHUNK 8u
#define GDN_TILE_COLS 32u

__device__ __forceinline__ void gdn_run_recurrence_tile32(
    float* __restrict__ arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel,
    unsigned int v_row_stride,
    bool save_checkpoints,
    float* __restrict__ s_sh,
    float* __restrict__ k_sh,
    float* __restrict__ q_sh
) {
    unsigned int heads_total = batch * heads;
    if (heads_total == 0u || n > GDN_MAX_N || blockDim.x > GDN_TILE_COLS) return;
    unsigned int tiles_per_head = gridDim.x / heads_total;
    if (tiles_per_head == 0u) tiles_per_head = 1u;
    unsigned int gid = blockIdx.x / tiles_per_head;
    unsigned int tile = blockIdx.x % tiles_per_head;
    if (gid >= heads_total) return;

    unsigned int bi = gid / heads;
    unsigned int hi = gid % heads;
    unsigned int tx = threadIdx.x;
    unsigned int j = tile * blockDim.x + tx;
    bool active = (j < n);
    float scale = rsqrtf((float)n);

    unsigned int hs_n = heads * n;
    unsigned long long state_base = state_off + (unsigned long long)gid * n * n;
    const float* state_in = arena + state_base;
    float* state_rw = arena + state_base;
    float* out_dst = arena + dst_off;
    unsigned long long out_elems = (unsigned long long)batch * seq * hs_n;
    float* ckpt_base = arena + dst_off + out_elems;

    if (active) {
        if (use_carry != 0u) {
            for (unsigned int i = 0u; i < n; ++i) {
                s_sh[i * GDN_TILE_COLS + tx] = state_in[i * n + j];
            }
        } else {
            for (unsigned int i = 0u; i < n; ++i) {
                s_sh[i * GDN_TILE_COLS + tx] = 0.0f;
            }
        }
    }

    for (unsigned int t_base = 0u; t_base < seq; t_base += GDN_T_CHUNK) {
        unsigned int t_len = seq - t_base;
        if (t_len > GDN_T_CHUNK) t_len = GDN_T_CHUNK;

        unsigned int total_kq = t_len * n;
        for (unsigned int idx = tx; idx < total_kq; idx += blockDim.x) {
            unsigned int tt = idx / n;
            unsigned int ii = idx % n;
            unsigned int ti = t_base + tt;
            unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
            unsigned int sh_idx = tt * GDN_MAX_N + ii;
            k_sh[sh_idx] = arena[k_off + qkv_step + ii];
            q_sh[sh_idx] = arena[q_off + qkv_step + ii];
        }
        __syncthreads();

        if (active) {
            for (unsigned int tt = 0u; tt < t_len; ++tt) {
                unsigned int ti = t_base + tt;
                unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
                unsigned int v_step = (bi * seq + ti) * v_row_stride + hi * n;
                unsigned int gb_step = bi * seq * heads + ti * heads + hi;

                float g_t = arena[g_off + gb_step];
                float beta_t = arena[beta_off + gb_step];
                const float* k_ptr = k_sh + tt * GDN_MAX_N;
                const float* q_ptr = q_sh + tt * GDN_MAX_N;

                float sk = 0.0f;
                if (ti == 0u && use_carry == 0u) {
                    for (unsigned int i = 0u; i < n; ++i) {
                        s_sh[i * GDN_TILE_COLS + tx] = 0.0f;
                    }
                } else if (gate_per_channel == 0u) {
                    float g_exp = expf(g_t);
                    for (unsigned int i = 0u; i < n; ++i) {
                        float s = s_sh[i * GDN_TILE_COLS + tx] * g_exp;
                        s_sh[i * GDN_TILE_COLS + tx] = s;
                        sk += s * k_ptr[i];
                    }
                } else {
                    for (unsigned int i = 0u; i < n; ++i) {
                        float a = expf(arena[g_off + qkv_step + i]);
                        float s = s_sh[i * GDN_TILE_COLS + tx] * a;
                        s_sh[i * GDN_TILE_COLS + tx] = s;
                        sk += s * k_ptr[i];
                    }
                }

                float delta = (arena[v_off + v_step + j] - sk) * beta_t;
                float q_acc = 0.0f;
                if (save_checkpoints) {
                    float* ckpt_cur =
                        ckpt_base + (unsigned long long)((bi * seq + ti) * heads + hi) * n * n;
                    for (unsigned int i = 0u; i < n; ++i) {
                        float s_new = s_sh[i * GDN_TILE_COLS + tx] + k_ptr[i] * delta;
                        s_sh[i * GDN_TILE_COLS + tx] = s_new;
                        ckpt_cur[i * n + j] = s_new;
                        q_acc += s_new * q_ptr[i];
                    }
                } else if (ti + 1u == seq) {
                    for (unsigned int i = 0u; i < n; ++i) {
                        float s_new = s_sh[i * GDN_TILE_COLS + tx] + k_ptr[i] * delta;
                        s_sh[i * GDN_TILE_COLS + tx] = s_new;
                        state_rw[i * n + j] = s_new;
                        q_acc += s_new * q_ptr[i];
                    }
                } else {
                    for (unsigned int i = 0u; i < n; ++i) {
                        float s_new = s_sh[i * GDN_TILE_COLS + tx] + k_ptr[i] * delta;
                        s_sh[i * GDN_TILE_COLS + tx] = s_new;
                        q_acc += s_new * q_ptr[i];
                    }
                }
                out_dst[qkv_step + j] = q_acc * scale;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void gdn_step_col_generic(
    const float* __restrict__ arena,
    float* __restrict__ out_dst,
    float* __restrict__ s_dst,
    const float* __restrict__ s_src,
    bool zero_src,
    unsigned long long q_row,
    unsigned long long k_row,
    unsigned long long v_row,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned int qkv_step,
    unsigned int gb_step,
    unsigned int n,
    unsigned int j,
    unsigned int gate_per_channel,
    float scale,
    float* sk_sh
) {
    float g_t = arena[g_off + gb_step];
    float beta_t = arena[beta_off + gb_step];
    float g_exp = expf(g_t);

    if (zero_src) {
        for (unsigned int i = 0u; i < n; ++i) {
            s_dst[i * n + j] = 0.0f;
        }
    } else {
        for (unsigned int i = 0u; i < n; ++i) {
            float a = (gate_per_channel != 0u) ? expf(arena[g_off + qkv_step + i]) : g_exp;
            s_dst[i * n + j] = s_src[i * n + j] * a;
        }
    }
    __syncthreads();

    float acc = 0.0f;
    for (unsigned int i = 0u; i < n; ++i) {
        acc += s_dst[i * n + j] * arena[k_row + i];
    }
    sk_sh[j] = acc;
    __syncthreads();

    sk_sh[j] = (arena[v_row + j] - sk_sh[j]) * beta_t;
    __syncthreads();

    for (unsigned int i = 0u; i < n; ++i) {
        float ki = arena[k_row + i];
        s_dst[i * n + j] += ki * sk_sh[j];
    }
    __syncthreads();

    acc = 0.0f;
    for (unsigned int i = 0u; i < n; ++i) {
        acc += s_dst[i * n + j] * arena[q_row + i];
    }
    out_dst[qkv_step + j] = acc * scale;
}

__device__ __forceinline__ void gdn_run_recurrence(
    float* __restrict__ arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel,
    unsigned int v_row_stride,
    bool save_checkpoints,
    float* __restrict__ s_sh,
    float* __restrict__ k_sh,
    float* __restrict__ q_sh
) {
    if (n <= GDN_MAX_N && blockDim.x <= GDN_TILE_COLS) {
        gdn_run_recurrence_tile32(
            arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off,
            batch, seq, heads, n, use_carry, gate_per_channel, v_row_stride,
            save_checkpoints, s_sh, k_sh, q_sh
        );
        return;
    }
    unsigned int gid = blockIdx.x;
    unsigned int j = threadIdx.x;
    if (n > GDN_MAX_N || gid >= batch * heads || j >= n) return;
    unsigned int bi = gid / heads;
    unsigned int hi = gid % heads;
    float scale = rsqrtf((float)n);
    unsigned int hs_n = heads * n;
    float* out_dst = arena + dst_off;

    if (save_checkpoints) {
        unsigned long long out_elems = (unsigned long long)batch * seq * hs_n;
        const float* state_in = arena + state_off + (unsigned long long)gid * n * n;
        float* ckpt_base = arena + dst_off + out_elems;
        for (unsigned int ti = 0u; ti < seq; ++ti) {
            unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
            unsigned int v_step = (bi * seq + ti) * v_row_stride + hi * n;
            unsigned int gb_step = bi * seq * heads + ti * heads + hi;
            float* ckpt_cur = ckpt_base + (unsigned long long)((bi * seq + ti) * heads + hi) * n * n;
            const float* src_mat = (ti == 0u)
                ? state_in
                : (ckpt_base + (unsigned long long)((bi * seq + (ti - 1u)) * heads + hi) * n * n);
            gdn_step_col_generic(
                arena, out_dst, ckpt_cur, src_mat, ti == 0u && use_carry == 0u,
                q_off + qkv_step, k_off + qkv_step, v_off + v_step,
                g_off, beta_off, qkv_step, gb_step, n, j, gate_per_channel, scale, k_sh
            );
        }
    } else {
        float* s_mat = arena + state_off + (unsigned long long)gid * n * n;
        if (use_carry == 0u) {
            for (unsigned int i = 0u; i < n; ++i) {
                s_mat[i * n + j] = 0.0f;
            }
        }
        __syncthreads();
        for (unsigned int ti = 0u; ti < seq; ++ti) {
            unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
            unsigned int v_step = (bi * seq + ti) * v_row_stride + hi * n;
            unsigned int gb_step = bi * seq * heads + ti * heads + hi;
            gdn_step_col_generic(
                arena, out_dst, s_mat, s_mat, false,
                q_off + qkv_step, k_off + qkv_step, v_off + v_step,
                g_off, beta_off, qkv_step, gb_step, n, j, gate_per_channel, scale, k_sh
            );
        }
    }
}

extern "C" __global__ void gated_delta_net(
    float* arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel
) {
    __shared__ float s_sh[GDN_MAX_N * GDN_TILE_COLS];
    __shared__ float k_sh[GDN_T_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_T_CHUNK * GDN_MAX_N];
    gdn_run_recurrence(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off,
        batch, seq, heads, n, use_carry, gate_per_channel, heads * n, false,
        s_sh, k_sh, q_sh
    );
}

extern "C" __global__ void gated_delta_net_strided(
    float* arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel,
    unsigned int v_row_stride
) {
    __shared__ float s_sh[GDN_MAX_N * GDN_TILE_COLS];
    __shared__ float k_sh[GDN_T_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_T_CHUNK * GDN_MAX_N];
    gdn_run_recurrence(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off,
        batch, seq, heads, n, use_carry, gate_per_channel, v_row_stride, false,
        s_sh, k_sh, q_sh
    );
}

// Multi-token checkpointed variant: keeps input `state` strictly read-only
// and writes `dst = [out (B*S*H*N), checkpoints (B*S*H*N*N)]` in one launch.
extern "C" __global__ void gated_delta_net_ckpt(
    float* arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel
) {
    __shared__ float s_sh[GDN_MAX_N * GDN_TILE_COLS];
    __shared__ float k_sh[GDN_T_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_T_CHUNK * GDN_MAX_N];
    gdn_run_recurrence(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off,
        batch, seq, heads, n, use_carry, gate_per_channel, heads * n, true,
        s_sh, k_sh, q_sh
    );
}

extern "C" __global__ void gated_delta_net_ckpt_strided(
    float* arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int use_carry,
    unsigned int gate_per_channel,
    unsigned int v_row_stride
) {
    __shared__ float s_sh[GDN_MAX_N * GDN_TILE_COLS];
    __shared__ float k_sh[GDN_T_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_T_CHUNK * GDN_MAX_N];
    gdn_run_recurrence(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off,
        batch, seq, heads, n, use_carry, gate_per_channel, v_row_stride, true,
        s_sh, k_sh, q_sh
    );
}

// Lazy GDN rollback variant using a `ring_slots`-entry chained update-word ring.
// `ctrl_off` holds 4 f32-encoded control values:
//   [0] replay_start  (0 .. ring_slots-1)
//   [1] replay_count  (0 .. ring_slots)
//   [2] write_start   (0 .. ring_slots-1)
//   [3] flush_flag    (0 or 1; when 1, replayed S_base is written back to state_off)
// Each ring slot stores [k (heads*n) | delta (heads*n) | g_exp (heads)].
extern "C" __global__ void gated_delta_net_lazy_strided(
    float* arena,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long g_off,
    unsigned long long beta_off,
    unsigned long long state_off,
    unsigned long long ring_off,
    unsigned long long ctrl_off,
    unsigned long long dst_off,
    unsigned int batch,
    unsigned int seq,
    unsigned int heads,
    unsigned int n,
    unsigned int gate_per_channel,
    unsigned int v_row_stride,
    unsigned int ring_slots
) {
    __shared__ float s_sh[GDN_MAX_N * GDN_TILE_COLS];
    __shared__ float k_sh[GDN_T_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_T_CHUNK * GDN_MAX_N];

    unsigned int heads_total = batch * heads;
    if (heads_total == 0u || n > GDN_MAX_N || blockDim.x > GDN_TILE_COLS || ring_slots == 0u) return;
    if (gate_per_channel != 0u) return;
    unsigned int tiles_per_head = gridDim.x / heads_total;
    if (tiles_per_head == 0u) tiles_per_head = 1u;
    unsigned int gid = blockIdx.x / tiles_per_head;
    unsigned int tile = blockIdx.x % tiles_per_head;
    if (gid >= heads_total) return;

    unsigned int bi = gid / heads;
    unsigned int hi = gid % heads;
    unsigned int tx = threadIdx.x;
    unsigned int j = tile * blockDim.x + tx;
    bool active = (j < n);
    float scale = rsqrtf((float)n);

    unsigned int replay_start = (unsigned int)arena[ctrl_off + 0ull];
    unsigned int replay_count = (unsigned int)arena[ctrl_off + 1ull];
    unsigned int write_start  = (unsigned int)arena[ctrl_off + 2ull];
    unsigned int flush_flag   = (unsigned int)arena[ctrl_off + 3ull];

    unsigned int hs_n = heads * n;
    unsigned long long state_base = state_off + (unsigned long long)gid * n * n;
    const float* state_in = arena + state_base;
    float* state_rw = arena + state_base;
    float* out_dst = arena + dst_off;
    unsigned long long slot_stride = 2ull * (unsigned long long)hs_n + (unsigned long long)heads;

    if (active) {
        for (unsigned int i = 0u; i < n; ++i) {
            s_sh[i * GDN_TILE_COLS + tx] = state_in[i * n + j];
        }
    }

    for (unsigned int p = 0u; p < replay_count; ++p) {
        unsigned int slot = replay_start + p;
        if (slot >= ring_slots) slot %= ring_slots;
        unsigned long long slot_base = ring_off + (unsigned long long)slot * slot_stride;
        unsigned long long k_slot = slot_base + (unsigned long long)hi * n;
        unsigned long long d_slot = slot_base + (unsigned long long)hs_n + (unsigned long long)hi * n;
        unsigned long long g_slot = slot_base + 2ull * (unsigned long long)hs_n + (unsigned long long)hi;

        for (unsigned int idx = tx; idx < n; idx += blockDim.x) {
            k_sh[idx] = arena[k_slot + idx];
        }
        __syncthreads();

        if (active) {
            float g_exp = arena[g_slot];
            float delta_j = arena[d_slot + j];
            for (unsigned int i = 0u; i < n; ++i) {
                float s = s_sh[i * GDN_TILE_COLS + tx] * g_exp;
                s_sh[i * GDN_TILE_COLS + tx] = s + k_sh[i] * delta_j;
            }
        }
        __syncthreads();
    }

    if (flush_flag != 0u && active) {
        for (unsigned int i = 0u; i < n; ++i) {
            state_rw[i * n + j] = s_sh[i * GDN_TILE_COLS + tx];
        }
    }

    for (unsigned int t_base = 0u; t_base < seq; t_base += GDN_T_CHUNK) {
        unsigned int t_len = seq - t_base;
        if (t_len > GDN_T_CHUNK) t_len = GDN_T_CHUNK;

        unsigned int total_kq = t_len * n;
        for (unsigned int idx = tx; idx < total_kq; idx += blockDim.x) {
            unsigned int tt = idx / n;
            unsigned int ii = idx % n;
            unsigned int ti = t_base + tt;
            unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
            unsigned int sh_idx = tt * GDN_MAX_N + ii;
            k_sh[sh_idx] = arena[k_off + qkv_step + ii];
            q_sh[sh_idx] = arena[q_off + qkv_step + ii];
        }
        __syncthreads();

        for (unsigned int tt = 0u; tt < t_len; ++tt) {
            unsigned int ti = t_base + tt;
            unsigned int qkv_step = bi * seq * hs_n + ti * hs_n + hi * n;
            unsigned int v_step = (bi * seq + ti) * v_row_stride + hi * n;
            unsigned int gb_step = bi * seq * heads + ti * heads + hi;
            const float* k_ptr = k_sh + tt * GDN_MAX_N;
            const float* q_ptr = q_sh + tt * GDN_MAX_N;

            unsigned int w_slot = write_start + ti;
            if (w_slot >= ring_slots) w_slot %= ring_slots;
            unsigned long long w_base = ring_off + (unsigned long long)w_slot * slot_stride;
            unsigned long long wk_slot = w_base + (unsigned long long)hi * n;
            unsigned long long wd_slot = w_base + (unsigned long long)hs_n + (unsigned long long)hi * n;
            unsigned long long wg_slot = w_base + 2ull * (unsigned long long)hs_n + (unsigned long long)hi;

            float g_exp = expf(arena[g_off + gb_step]);
            if (active) {
                float beta_t = arena[beta_off + gb_step];
                float sk = 0.0f;
                for (unsigned int i = 0u; i < n; ++i) {
                    float s = s_sh[i * GDN_TILE_COLS + tx] * g_exp;
                    s_sh[i * GDN_TILE_COLS + tx] = s;
                    sk += s * k_ptr[i];
                }
                float delta = (arena[v_off + v_step + j] - sk) * beta_t;
                float q_acc = 0.0f;
                for (unsigned int i = 0u; i < n; ++i) {
                    float s_new = s_sh[i * GDN_TILE_COLS + tx] + k_ptr[i] * delta;
                    s_sh[i * GDN_TILE_COLS + tx] = s_new;
                    q_acc += s_new * q_ptr[i];
                }
                arena[wd_slot + j] = delta;
                out_dst[qkv_step + j] = q_acc * scale;
            }
            if (tile == 0u) {
                if (tx == 0u) {
                    arena[wg_slot] = g_exp;
                }
                for (unsigned int i = tx; i < n; i += blockDim.x) {
                    arena[wk_slot + i] = k_ptr[i];
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float gdn_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, v, off, 32);
    }
    return v;
}

#define GDN_FUSED3_CHUNK 16u

__device__ __forceinline__ void gdn_cf_xpose_4x4(
    float& c0, float& c1, float& c2, float& c3, unsigned int ql
) {
    float p0 = (ql & 1u) ? c1 : c0;
    float q0 = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, (ql & 1u) ? c0 : c1, 1, 32);
    float p2 = (ql & 1u) ? c3 : c2;
    float q2 = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, (ql & 1u) ? c2 : c3, 1, 32);
    float a0 = (ql & 1u) ? q0 : p0;
    float a1 = (ql & 1u) ? p0 : q0;
    float b0 = (ql & 1u) ? q2 : p2;
    float b1 = (ql & 1u) ? p2 : q2;
    float s0 = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, (ql & 2u) ? a0 : b0, 2, 32);
    float s1 = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, (ql & 2u) ? a1 : b1, 2, 32);
    c0 = (ql & 2u) ? s0 : a0;
    c1 = (ql & 2u) ? s1 : a1;
    c2 = (ql & 2u) ? b0 : s0;
    c3 = (ql & 2u) ? b1 : s1;
}

// 3-into-1 fused Conv1dRing + GdnPrep + GatedDeltaNetLazy (`s <= 16`, `k == 4`, `state == 128`).
// Grid: (nv * tiles_per_head, 1, 1) with tiles_per_head in {1, 2}; Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_gdn_lazy_fused3(
    float* arena,
    unsigned long long x_off,
    unsigned long long conv_ring_off,
    unsigned long long conv_w_off,
    unsigned long long ctrl_off,
    unsigned long long alpha_off,
    unsigned long long beta_off,
    unsigned long long ssm_a_off,
    unsigned long long dt_bias_off,
    unsigned long long pad_off,
    unsigned long long state_off,
    unsigned long long ring_off,
    unsigned long long dst_off,
    unsigned int seq,
    unsigned int nk,
    unsigned int nv,
    unsigned int conv_ring_slots,
    unsigned int ring_slots,
    unsigned int has_pad,
    float eps
) {
    __shared__ float k_sh[GDN_FUSED3_CHUNK * GDN_MAX_N];
    __shared__ float q_sh[GDN_FUSED3_CHUNK * GDN_MAX_N];
    __shared__ float v_sh[GDN_FUSED3_CHUNK * GDN_MAX_N];
    __shared__ float g_exp_sh[GDN_FUSED3_CHUNK];
    __shared__ float beta_sh[GDN_FUSED3_CHUNK];
    __shared__ float pad_sh[GDN_FUSED3_CHUNK];

    unsigned int heads = nv;
    unsigned int n = 128u;
    if (seq == 0u || seq > GDN_FUSED3_CHUNK || heads == 0u || nk == 0u || (heads % nk) != 0u) return;
    if (conv_ring_slots == 0u || ring_slots == 0u || blockDim.x != 256u) return;
    unsigned int tiles_per_head = gridDim.x / heads;
    if (tiles_per_head == 0u) tiles_per_head = 1u;
    unsigned int hi = blockIdx.x / tiles_per_head;
    unsigned int tile = blockIdx.x % tiles_per_head;
    if (hi >= heads) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    float scale = rsqrtf((float)n);
    float n_inv = 1.0f / (float)n;

    unsigned int replay_start = (unsigned int)arena[ctrl_off + 0ull];
    unsigned int replay_count = (unsigned int)arena[ctrl_off + 1ull];
    unsigned int write_start  = (unsigned int)arena[ctrl_off + 2ull];
    unsigned int flush_flag   = (unsigned int)arena[ctrl_off + 3ull];
    unsigned int conv_write   = (unsigned int)arena[ctrl_off + 4ull];

    unsigned int key_dim = nk * n;
    unsigned int conv_dim = 2u * key_dim + heads * n;
    unsigned int kh = hi % nk;
    unsigned int hs_n = heads * n;
    unsigned long long state_base = state_off + (unsigned long long)hi * n * n;
    const float* state_in = arena + state_base;
    float* state_rw = arena + state_base;
    float* out_dst = arena + dst_off;
    unsigned long long slot_stride = 2ull * (unsigned long long)hs_n + (unsigned long long)heads;

    // Phase 1: 8-wave role-split Conv1d + SiLU + L2-norm (Q/K computed once per head, never 4x).
    // Warps 0,4 -> Q (even/odd rows), Warps 1,5 -> K, Warps 2,6 -> V, Warp 3 -> alpha/beta/pad.
    if ((warp & 3u) == 0u) {
        unsigned int r_start = warp >> 2u;
        for (unsigned int row = r_start; row < seq; row += 2u) {
            unsigned int w_slot = (conv_write + row) % conv_ring_slots;
            float val[4];
            float sum4 = 0.0f;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                unsigned int idx = m * 32u + lane;
                unsigned int c = kh * n + idx;
                float conv_val = 0.0f;
                #pragma unroll
                for (unsigned int jj = 0u; jj < 4u; ++jj) {
                    unsigned int p_t = jj + row;
                    float pv;
                    if (p_t < 3u) {
                        unsigned int rel = 3u - p_t;
                        unsigned int r_slot = (conv_write + conv_ring_slots - (rel % conv_ring_slots)) % conv_ring_slots;
                        pv = arena[conv_ring_off + (unsigned long long)r_slot * conv_dim + c];
                    } else {
                        pv = arena[x_off + (unsigned long long)(p_t - 3u) * conv_dim + c];
                    }
                    float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
                    conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
                }
                if (hi < nk && tile == 0u) {
                    arena[conv_ring_off + (unsigned long long)w_slot * conv_dim + c] =
                        arena[x_off + (unsigned long long)row * conv_dim + c];
                }
                float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
                val[m] = conv_val / (1.0f + expf(nx));
                sum4 += val[m];
            }
            float mean = gdn_warp_sum32(sum4) * n_inv;
            float dev4 = 0.0f;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                float d = val[m] - mean;
                dev4 += d * d;
            }
            float dev = gdn_warp_sum32(dev4);
            float inv_rms = (1.0f / sqrtf(dev * n_inv + mean * mean + eps * n_inv)) * scale;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                q_sh[row * GDN_MAX_N + m * 32u + lane] = val[m] * inv_rms;
            }
        }
    } else if ((warp & 3u) == 1u) {
        unsigned int r_start = warp >> 2u;
        for (unsigned int row = r_start; row < seq; row += 2u) {
            unsigned int w_slot = (conv_write + row) % conv_ring_slots;
            float val[4];
            float sum4 = 0.0f;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                unsigned int idx = m * 32u + lane;
                unsigned int c = key_dim + kh * n + idx;
                float conv_val = 0.0f;
                #pragma unroll
                for (unsigned int jj = 0u; jj < 4u; ++jj) {
                    unsigned int p_t = jj + row;
                    float pv;
                    if (p_t < 3u) {
                        unsigned int rel = 3u - p_t;
                        unsigned int r_slot = (conv_write + conv_ring_slots - (rel % conv_ring_slots)) % conv_ring_slots;
                        pv = arena[conv_ring_off + (unsigned long long)r_slot * conv_dim + c];
                    } else {
                        pv = arena[x_off + (unsigned long long)(p_t - 3u) * conv_dim + c];
                    }
                    float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
                    conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
                }
                if (hi < nk && tile == 0u) {
                    arena[conv_ring_off + (unsigned long long)w_slot * conv_dim + c] =
                        arena[x_off + (unsigned long long)row * conv_dim + c];
                }
                float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
                val[m] = conv_val / (1.0f + expf(nx));
                sum4 += val[m];
            }
            float mean = gdn_warp_sum32(sum4) * n_inv;
            float dev4 = 0.0f;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                float d = val[m] - mean;
                dev4 += d * d;
            }
            float dev = gdn_warp_sum32(dev4);
            float inv_rms = (1.0f / sqrtf(dev * n_inv + mean * mean + eps * n_inv)) * scale;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                k_sh[row * GDN_MAX_N + m * 32u + lane] = val[m] * inv_rms;
            }
        }
    } else if ((warp & 3u) == 2u) {
        unsigned int r_start = warp >> 2u;
        for (unsigned int row = r_start; row < seq; row += 2u) {
            unsigned int w_slot = (conv_write + row) % conv_ring_slots;
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                unsigned int idx = m * 32u + lane;
                unsigned int c = 2u * key_dim + hi * n + idx;
                float conv_val = 0.0f;
                #pragma unroll
                for (unsigned int jj = 0u; jj < 4u; ++jj) {
                    unsigned int p_t = jj + row;
                    float pv;
                    if (p_t < 3u) {
                        unsigned int rel = 3u - p_t;
                        unsigned int r_slot = (conv_write + conv_ring_slots - (rel % conv_ring_slots)) % conv_ring_slots;
                        pv = arena[conv_ring_off + (unsigned long long)r_slot * conv_dim + c];
                    } else {
                        pv = arena[x_off + (unsigned long long)(p_t - 3u) * conv_dim + c];
                    }
                    float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
                    conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
                }
                if (tile == 0u) {
                    arena[conv_ring_off + (unsigned long long)w_slot * conv_dim + c] =
                        arena[x_off + (unsigned long long)row * conv_dim + c];
                }
                float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
                v_sh[row * GDN_MAX_N + idx] = conv_val / (1.0f + expf(nx));
            }
        }
    } else if (warp == 3u && lane < seq) {
        unsigned int gb_idx = lane * heads + hi;
        float a = arena[alpha_off + gb_idx] + arena[dt_bias_off + hi];
        float sp = (a > 20.0f) ? a : log1pf(expf(a));
        float g_val = arena[ssm_a_off + hi] * sp;
        float bv = arena[beta_off + gb_idx];
        float nx = fminf(fmaxf(-bv, -88.0f), 88.0f);
        float b_val = 1.0f / (1.0f + expf(nx));
        float keep = 1.0f;
        if (has_pad != 0u) {
            keep = arena[pad_off + lane];
            g_val *= keep;
            b_val *= keep;
        }
        pad_sh[lane] = keep;
        g_exp_sh[lane] = expf(g_val);
        beta_sh[lane] = b_val;
    }
    __syncthreads();

    // Phase 2: 2 passes x 64 cols with register-resident state and zero-LDS 4x4 XOR transpose.
    unsigned int half_w = lane >> 4u;
    unsigned int h_lane = lane & 15u;
    unsigned int r_g = h_lane >> 2u;
    unsigned int ql = h_lane & 3u;
    bool state_vec4 = ((state_base & 3ull) == 0ull);

    unsigned int pass_start = (tiles_per_head >= 2u) ? tile : 0u;
    unsigned int pass_end = (tiles_per_head >= 2u) ? (tile + 1u) : 2u;
    #pragma nounroll
    for (unsigned int pass = pass_start; pass < pass_end; ++pass) {
        unsigned int col_base = pass * 64u + warp * 8u + half_w * 4u;
        unsigned int col = col_base + ql;
        float s_col[32];

        #pragma unroll
        for (unsigned int blk = 0u; blk < 8u; ++blk) {
            unsigned int ld_row = blk * 16u + h_lane;
            float c0, c1, c2, c3;
            if (state_vec4) {
                float4 fv = *reinterpret_cast<const float4*>(state_in + (unsigned long long)ld_row * n + col_base);
                c0 = fv.x; c1 = fv.y; c2 = fv.z; c3 = fv.w;
            } else {
                const float* sp = state_in + (unsigned long long)ld_row * n + col_base;
                c0 = sp[0]; c1 = sp[1]; c2 = sp[2]; c3 = sp[3];
            }
            gdn_cf_xpose_4x4(c0, c1, c2, c3, ql);
            s_col[blk * 4u + 0u] = c0;
            s_col[blk * 4u + 1u] = c1;
            s_col[blk * 4u + 2u] = c2;
            s_col[blk * 4u + 3u] = c3;
        }

        for (unsigned int p = 0u; p < replay_count; ++p) {
            unsigned int slot = replay_start + p;
            if (slot >= ring_slots) slot %= ring_slots;
            unsigned long long slot_base = ring_off + (unsigned long long)slot * slot_stride;
            unsigned long long k_slot = slot_base + (unsigned long long)hi * n;
            unsigned long long d_slot = slot_base + (unsigned long long)hs_n + (unsigned long long)hi * n;
            unsigned long long g_slot = slot_base + 2ull * (unsigned long long)hs_n + (unsigned long long)hi;

            float g_exp = arena[g_slot];
            float delta_c = arena[d_slot + col];
            #pragma unroll
            for (unsigned int blk = 0u; blk < 8u; ++blk) {
                unsigned int r0 = blk * 16u + r_g * 4u;
                #pragma unroll
                for (unsigned int sub = 0u; sub < 4u; ++sub) {
                    float s = s_col[blk * 4u + sub] * g_exp;
                    s_col[blk * 4u + sub] = s + arena[k_slot + r0 + sub] * delta_c;
                }
            }
        }

        if (flush_flag != 0u) {
            #pragma unroll
            for (unsigned int blk = 0u; blk < 8u; ++blk) {
                unsigned int st_row = blk * 16u + h_lane;
                float c0 = s_col[blk * 4u + 0u];
                float c1 = s_col[blk * 4u + 1u];
                float c2 = s_col[blk * 4u + 2u];
                float c3 = s_col[blk * 4u + 3u];
                gdn_cf_xpose_4x4(c0, c1, c2, c3, ql);
                if (state_vec4) {
                    *reinterpret_cast<float4*>(state_rw + (unsigned long long)st_row * n + col_base) =
                        make_float4(c0, c1, c2, c3);
                } else {
                    float* sp = state_rw + (unsigned long long)st_row * n + col_base;
                    sp[0] = c0; sp[1] = c1; sp[2] = c2; sp[3] = c3;
                }
            }
        }

        for (unsigned int ti = 0u; ti < seq; ++ti) {
            if (has_pad != 0u && pad_sh[ti] < 0.5f) {
                if (r_g == 0u) {
                    out_dst[ti * hs_n + hi * n + col] = 0.0f;
                }
                continue;
            }
            const float* k_ptr = k_sh + ti * GDN_MAX_N;
            const float* q_ptr = q_sh + ti * GDN_MAX_N;

            unsigned int w_slot = write_start + ti;
            if (w_slot >= ring_slots) w_slot %= ring_slots;
            unsigned long long w_base = ring_off + (unsigned long long)w_slot * slot_stride;
            unsigned long long wk_slot = w_base + (unsigned long long)hi * n;
            unsigned long long wd_slot = w_base + (unsigned long long)hs_n + (unsigned long long)hi * n;
            unsigned long long wg_slot = w_base + 2ull * (unsigned long long)hs_n + (unsigned long long)hi;

            float g_exp = g_exp_sh[ti];
            float beta_t = beta_sh[ti];
            float sk = 0.0f;
            #pragma unroll
            for (unsigned int blk = 0u; blk < 8u; ++blk) {
                unsigned int r0 = blk * 16u + r_g * 4u;
                #pragma unroll
                for (unsigned int sub = 0u; sub < 4u; ++sub) {
                    float s = s_col[blk * 4u + sub] * g_exp;
                    s_col[blk * 4u + sub] = s;
                    sk = fmaf(s, k_ptr[r0 + sub], sk);
                }
            }
            sk += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, sk, 4, 32);
            sk += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, sk, 8, 32);

            float delta = (v_sh[ti * GDN_MAX_N + col] - sk) * beta_t;
            float q_acc = 0.0f;
            #pragma unroll
            for (unsigned int blk = 0u; blk < 8u; ++blk) {
                unsigned int r0 = blk * 16u + r_g * 4u;
                #pragma unroll
                for (unsigned int sub = 0u; sub < 4u; ++sub) {
                    float s_new = fmaf(k_ptr[r0 + sub], delta, s_col[blk * 4u + sub]);
                    s_col[blk * 4u + sub] = s_new;
                    q_acc = fmaf(s_new, q_ptr[r0 + sub], q_acc);
                }
            }
            q_acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, q_acc, 4, 32);
            q_acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, q_acc, 8, 32);

            if (r_g == 0u) {
                arena[wd_slot + col] = delta;
                out_dst[ti * hs_n + hi * n + col] = q_acc * scale;
            }
            if (pass == 0u && warp < 4u) {
                unsigned int k_idx = warp * 32u + lane;
                arena[wk_slot + k_idx] = k_ptr[k_idx];
                if (tid == 0u) {
                    arena[wg_slot] = g_exp;
                }
            }
        }
    }
}

// 3-into-1 fused Conv1d + GdnPrep + GatedDeltaNet for decode `s == 1`, `k == 4`, `state == 128`.
// Grid: (heads * 4, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void qwen4_gdn_fused3_m1(
    float* arena,
    unsigned long long x_off,
    unsigned long long conv_state_off,
    unsigned long long conv_w_off,
    unsigned long long shift_off,
    unsigned long long conv_out_off,
    unsigned long long alpha_off,
    unsigned long long beta_off,
    unsigned long long ssm_a_off,
    unsigned long long dt_bias_off,
    unsigned long long pad_off,
    unsigned long long state_off,
    unsigned long long dst_off,
    unsigned int nk,
    unsigned int nv,
    unsigned int has_shift,
    unsigned int has_pad,
    float eps
) {
    __shared__ float k_sh[GDN_MAX_N];
    __shared__ float q_sh[GDN_MAX_N];

    unsigned int heads = nv;
    unsigned int n = 128u;
    if (heads == 0u || nk == 0u || (heads % nk) != 0u || blockDim.x != 32u) return;
    unsigned int tiles_per_head = gridDim.x / heads;
    if (tiles_per_head == 0u) tiles_per_head = 1u;
    unsigned int hi = blockIdx.x / tiles_per_head;
    unsigned int tile = blockIdx.x % tiles_per_head;
    if (hi >= heads) return;

    unsigned int tx = threadIdx.x;
    unsigned int j = tile * 32u + tx;
    bool active = (j < n);
    float scale = rsqrtf((float)n);
    float n_inv = 1.0f / (float)n;
    unsigned int key_dim = nk * n;
    unsigned int conv_dim = 2u * key_dim + heads * n;
    unsigned int kh = hi % nk;
    int sh = (has_shift != 0u) ? (int)rintf(arena[shift_off]) : 0;

    // 1) q[kh]
    {
        float val[4];
        float sum4 = 0.0f;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            unsigned int idx = m * 32u + tx;
            unsigned int c = kh * n + idx;
            float conv_val = 0.0f;
            #pragma unroll
            for (unsigned int jj = 0u; jj < 4u; ++jj) {
                float pv = (jj < 3u)
                    ? arena[conv_state_off + (unsigned long long)jj * conv_dim + c]
                    : arena[x_off + c];
                float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
                conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
            }
            if (hi < nk && tile == 0u) {
                for (unsigned int t = 0u; t < 3u; ++t) {
                    int sidx = 1 + (int)t + sh;
                    if (sidx < 0) sidx = 0;
                    if (sidx > 3) sidx = 3;
                    arena[conv_out_off + (unsigned long long)(1u + t) * conv_dim + c] =
                        (sidx < 3) ? arena[conv_state_off + (unsigned long long)sidx * conv_dim + c] : arena[x_off + c];
                }
            }
            float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
            val[m] = conv_val / (1.0f + expf(nx));
            sum4 += val[m];
        }
        float mean = gdn_warp_sum32(sum4) * n_inv;
        float dev4 = 0.0f;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            float d = val[m] - mean;
            dev4 += d * d;
        }
        float dev = gdn_warp_sum32(dev4);
        float inv_rms = (1.0f / sqrtf(dev * n_inv + mean * mean + eps * n_inv)) * scale;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            q_sh[m * 32u + tx] = val[m] * inv_rms;
        }
    }

    // 2) k[kh]
    {
        float val[4];
        float sum4 = 0.0f;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            unsigned int idx = m * 32u + tx;
            unsigned int c = key_dim + kh * n + idx;
            float conv_val = 0.0f;
            #pragma unroll
            for (unsigned int jj = 0u; jj < 4u; ++jj) {
                float pv = (jj < 3u)
                    ? arena[conv_state_off + (unsigned long long)jj * conv_dim + c]
                    : arena[x_off + c];
                float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
                conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
            }
            if (hi < nk && tile == 0u) {
                for (unsigned int t = 0u; t < 3u; ++t) {
                    int sidx = 1 + (int)t + sh;
                    if (sidx < 0) sidx = 0;
                    if (sidx > 3) sidx = 3;
                    arena[conv_out_off + (unsigned long long)(1u + t) * conv_dim + c] =
                        (sidx < 3) ? arena[conv_state_off + (unsigned long long)sidx * conv_dim + c] : arena[x_off + c];
                }
            }
            float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
            val[m] = conv_val / (1.0f + expf(nx));
            sum4 += val[m];
        }
        float mean = gdn_warp_sum32(sum4) * n_inv;
        float dev4 = 0.0f;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            float d = val[m] - mean;
            dev4 += d * d;
        }
        float dev = gdn_warp_sum32(dev4);
        float inv_rms = (1.0f / sqrtf(dev * n_inv + mean * mean + eps * n_inv)) * scale;
        #pragma unroll
        for (unsigned int m = 0u; m < 4u; ++m) {
            k_sh[m * 32u + tx] = val[m] * inv_rms;
        }
    }

    // 3) v[hi][j] + export next_state
    float v_val = 0.0f;
    if (active) {
        unsigned int c = 2u * key_dim + hi * n + j;
        float conv_val = 0.0f;
        #pragma unroll
        for (unsigned int jj = 0u; jj < 4u; ++jj) {
            float pv = (jj < 3u)
                ? arena[conv_state_off + (unsigned long long)jj * conv_dim + c]
                : arena[x_off + c];
            float term = __fmul_rn(pv, arena[conv_w_off + (unsigned long long)c * 4ull + jj]);
            conv_val = (jj == 0u) ? term : __fadd_rn(conv_val, term);
        }
        for (unsigned int t = 0u; t < 3u; ++t) {
            int sidx = 1 + (int)t + sh;
            if (sidx < 0) sidx = 0;
            if (sidx > 3) sidx = 3;
            arena[conv_out_off + (unsigned long long)(1u + t) * conv_dim + c] =
                (sidx < 3) ? arena[conv_state_off + (unsigned long long)sidx * conv_dim + c] : arena[x_off + c];
        }
        float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
        v_val = conv_val / (1.0f + expf(nx));
    }

    // 4) g_exp, beta_t + 1-step recurrence directly in registers against state_rw (no 16 KiB s_sh needed!)
    float a = arena[alpha_off + hi] + arena[dt_bias_off + hi];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    float g_val = arena[ssm_a_off + hi] * sp;
    float bv = arena[beta_off + hi];
    float b_val = 1.0f / (1.0f + expf(fminf(fmaxf(-bv, -88.0f), 88.0f)));
    if (has_pad != 0u) {
        float keep = arena[pad_off];
        g_val *= keep;
        b_val *= keep;
    }
    float g_exp = expf(g_val);
    __syncthreads();

    if (active) {
        unsigned long long state_base = state_off + (unsigned long long)hi * n * n;
        float* state_rw = arena + state_base;
        // Pass 1: decay S and compute S^T k (saves 128 regs + 16 KiB LDS vs buffering s_sh!).
        // Even better: stream state_rw once into sk, then write-and-dot? No, sk needs all 128 i before delta is known,
        // so use __shared__ s_sh[128 * 32] (16 KiB) so state_rw is read ONCE and written ONCE!
        // Wait: 16 KiB LDS on 1 wave32 CTA leaves 4+ CTAs/CU; let's check registers vs DRAM:
        // Wait: 2nd read of state_rw (64 KiB) would be L2 hit, OR 16 KiB s_sh? Using s_sh matches gated_delta_net!
        float sk = 0.0f;
        for (unsigned int i = 0u; i < n; ++i) {
            sk += (state_rw[i * n + j] * g_exp) * k_sh[i];
        }
        float delta = (v_val - sk) * b_val;
        float q_acc = 0.0f;
        for (unsigned int i = 0u; i < n; ++i) {
            float s_new = state_rw[i * n + j] * g_exp + k_sh[i] * delta;
            state_rw[i * n + j] = s_new;
            q_acc += s_new * q_sh[i];
        }
        arena[dst_off + (unsigned long long)hi * n + j] = q_acc * scale;
    }
}

#define GDN_5L_LAYERS 5u
#define GDN_5L_CHUNK 4u

__device__ __forceinline__ unsigned short gdn_5l_f32_to_bf16(float v) {
    unsigned int u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float gdn_5l_bf16_to_f32(unsigned short b) {
    return __uint_as_float((unsigned int)b << 16);
}

// Per-layer descriptor in `arena` for `qwen4_gdn_lazy_fused3_5l` (12 uint64 offsets per layer).
struct GdnLayerDesc5l {
    unsigned long long x_off;
    unsigned long long conv_ring_off;
    unsigned long long conv_w_off;
    unsigned long long ctrl_off;
    unsigned long long alpha_off;
    unsigned long long beta_off;
    unsigned long long ssm_a_off;
    unsigned long long dt_bias_off;
    unsigned long long pad_off;
    unsigned long long state_off;
    unsigned long long ring_off;
    unsigned long long dst_off;
};

__device__ __forceinline__ unsigned int gdn_5l_pack_bf16x2(float a, float b) {
    return (unsigned int)gdn_5l_f32_to_bf16(a)
         | ((unsigned int)gdn_5l_f32_to_bf16(b) << 16u);
}

__device__ __forceinline__ void gdn_5l_unpack_bf16x2(unsigned int p, float& a, float& b) {
    a = __uint_as_float((p & 0xFFFFu) << 16u);
    b = __uint_as_float(p & 0xFFFF0000u);
}

__device__ __forceinline__ unsigned int gdn_5l_wrap_sub(unsigned int base, unsigned int back, unsigned int mod) {
    unsigned int b = back;
    while (b >= mod) b -= mod;
    return (base >= b) ? (base - b) : (base + mod - b);
}

__device__ __forceinline__ unsigned int gdn_5l_wrap_add_fast(unsigned int base, unsigned int add, unsigned int mod) {
    unsigned int s = base + add;
    return (s >= mod) ? (s - mod) : s;
}

__device__ __forceinline__ unsigned int gdn_5l_wrap_add(unsigned int base, unsigned int add, unsigned int mod) {
    unsigned int s = base + add;
    while (s >= mod) s -= mod;
    return s;
}

template <int K>
__device__ __forceinline__ float gdn_5l_shfl_xor(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    int r = __builtin_amdgcn_ds_swizzle(__float_as_int(v), (K << 10) | 0x1F);
    return __int_as_float(r);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, K, 32);
#endif
}

__device__ __forceinline__ float gdn_5l_warp_sum32(float v) {
    v += gdn_5l_shfl_xor<16>(v);
    v += gdn_5l_shfl_xor<8>(v);
    v += gdn_5l_shfl_xor<4>(v);
    v += gdn_5l_shfl_xor<2>(v);
    v += gdn_5l_shfl_xor<1>(v);
    return v;
}

__device__ __forceinline__ void gdn_5l_xpose_4x4(
    float& c0, float& c1, float& c2, float& c3, unsigned int ql
) {
    float p0 = (ql & 1u) ? c1 : c0;
    float q0 = gdn_5l_shfl_xor<1>((ql & 1u) ? c0 : c1);
    float p2 = (ql & 1u) ? c3 : c2;
    float q2 = gdn_5l_shfl_xor<1>((ql & 1u) ? c2 : c3);
    float a0 = (ql & 1u) ? q0 : p0;
    float a1 = (ql & 1u) ? p0 : q0;
    float b0 = (ql & 1u) ? q2 : p2;
    float b1 = (ql & 1u) ? p2 : q2;
    float s0 = gdn_5l_shfl_xor<2>((ql & 2u) ? a0 : b0);
    float s1 = gdn_5l_shfl_xor<2>((ql & 2u) ? a1 : b1);
    c0 = (ql & 2u) ? s0 : a0;
    c1 = (ql & 2u) ? s1 : a1;
    c2 = (ql & 2u) ? b0 : s0;
    c3 = (ql & 2u) ? b1 : s1;
}

__device__ __forceinline__ void gdn_5l_conv_chunk(
    float* __restrict__ arena,
    const GdnLayerDesc5l* __restrict__ desc,
    unsigned int li,
    unsigned int hi,
    unsigned int kh,
    unsigned int nk,
    unsigned int nv,
    unsigned int conv_ring_slots,
    unsigned int has_pad,
    float eps,
    unsigned int chunk_base,
    unsigned int chunk_len,
    unsigned int seq,
    bool first_chunk,
    bool final_chunk,
    int* __restrict__ counters,
    unsigned int (*conv_plane)[GDN_5L_CHUNK][GDN_MAX_N / 2u],
    unsigned short (*window_plane)[3][GDN_MAX_N],
    float (*scalars)[GDN_5L_CHUNK],
    int* __restrict__ flag_sh
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int n = GDN_MAX_N;
    unsigned int key_dim = nk * n;
    unsigned int conv_dim = 2u * key_dim + nv * n;
    unsigned int conv_write = (unsigned int)flag_sh[5];

    if ((warp & 3u) < 3u) {
        const float* x_ptr = arena + desc->x_off;
        const float* cr_ptr = arena + desc->conv_ring_off;
        const float* cw_ptr = arena + desc->conv_w_off;
        unsigned int kind = warp & 3u; // 0: Q, 1: K, 2: V
        unsigned int r_start = warp >> 2u;
        unsigned int c_base = (kind == 0u) ? (kh * n)
                            : ((kind == 1u) ? (key_dim + kh * n) : (2u * key_dim + hi * n));

        for (unsigned int row = r_start; row < chunk_len; row += 2u) {
            float val[4];
            float sum_sq = 0.0f;
            #pragma unroll
            for (unsigned int half = 0u; half < 2u; ++half) {
                #pragma unroll
                for (unsigned int sub = 0u; sub < 2u; ++sub) {
                    unsigned int m = half * 2u + sub;
                    unsigned int idx = half * 64u + lane * 2u + sub;
                    unsigned int c = c_base + idx;
                    float conv_val = 0.0f;
                    #pragma unroll
                    for (unsigned int jj = 0u; jj < 4u; ++jj) {
                        int rel_t = (int)row + (int)jj - 3;
                        float pv;
                        if (rel_t < 0) {
                            if (first_chunk) {
                                unsigned int slot = gdn_5l_wrap_sub(conv_write, (unsigned int)(-rel_t), conv_ring_slots);
                                pv = cr_ptr[slot * conv_dim + c];
                            } else {
                                pv = gdn_5l_bf16_to_f32(window_plane[kind][3 + rel_t][idx]);
                            }
                        } else {
                            pv = x_ptr[(chunk_base + (unsigned int)rel_t) * conv_dim + c];
                        }
                        float w = cw_ptr[c * 4u + jj];
                        conv_val = (jj == 0u) ? (pv * w) : fmaf(pv, w, conv_val);
                    }
                    float nx = fminf(fmaxf(-conv_val, -88.0f), 88.0f);
                    float act = conv_val / (1.0f + expf(nx));
                    val[m] = act;
                    sum_sq = fmaf(act, act, sum_sq);
                }
            }
            float inv_rms = 1.0f;
            if (kind < 2u) {
                float norm_sq = gdn_5l_warp_sum32(sum_sq);
                inv_rms = rsqrtf(norm_sq + eps);
            }
            conv_plane[kind][row][lane]       = gdn_5l_pack_bf16x2(val[0] * inv_rms, val[1] * inv_rms);
            conv_plane[kind][row][32u + lane] = gdn_5l_pack_bf16x2(val[2] * inv_rms, val[3] * inv_rms);
        }
    } else if (warp == 3u && lane < chunk_len) {
        unsigned int ti = chunk_base + lane;
        unsigned int gb_idx = ti * nv + hi;
        float a = arena[desc->alpha_off + gb_idx]
                + arena[desc->dt_bias_off + hi];
        float sp = (a > 20.0f) ? a : log1pf(expf(a));
        float g_val = arena[desc->ssm_a_off + hi] * sp;
        float bv = arena[desc->beta_off + gb_idx];
        float b_val = 1.0f / (1.0f + expf(fminf(fmaxf(-bv, -88.0f), 88.0f)));
        float keep = 1.0f;
        if (has_pad != 0u) {
            keep = arena[desc->pad_off + ti];
            g_val *= keep;
            b_val *= keep;
        }
        scalars[0][lane] = expf(g_val);
        scalars[1][lane] = b_val;
        scalars[2][lane] = keep;
    }

    if (final_chunk) {
        if (tid == 0u) {
            flag_sh[0] = atomicAdd(&counters[li * nk + kh], 1);
        }
        __syncthreads();
        unsigned int v_per_k = nv / nk;
        bool is_last_qk = (flag_sh[0] == (int)(v_per_k - 1u));
        if (warp < 3u && ((warp == 2u) || is_last_qk)) {
            const float* x_ptr = arena + desc->x_off;
            float* cr_ptr = arena + desc->conv_ring_off;
            unsigned int c_base = (warp == 0u) ? (kh * n)
                                : ((warp == 1u) ? (key_dim + kh * n) : (2u * key_dim + hi * n));
            for (unsigned int row = 0u; row < seq; ++row) {
                unsigned int w_slot = gdn_5l_wrap_add(conv_write, row, conv_ring_slots);
                #pragma unroll
                for (unsigned int m = 0u; m < 4u; ++m) {
                    unsigned int c = c_base + m * 32u + lane;
                    cr_ptr[w_slot * conv_dim + c] = x_ptr[row * conv_dim + c];
                }
            }
        }
        if (tid == 0u && is_last_qk) {
            counters[li * nk + kh] = 0;
        }
    } else {
        __syncthreads();
        if ((warp & 4u) == 0u && (warp & 3u) < 3u) {
            const float* x_ptr = arena + desc->x_off;
            const float* cr_ptr = arena + desc->conv_ring_off;
            unsigned int kind = warp & 3u;
            unsigned int c_base = (kind == 0u) ? (kh * n)
                                : ((kind == 1u) ? (key_dim + kh * n) : (2u * key_dim + hi * n));
            #pragma unroll
            for (unsigned int m = 0u; m < 4u; ++m) {
                unsigned int idx = m * 32u + lane;
                unsigned int c = c_base + idx;
                #pragma unroll
                for (unsigned int k = 0u; k < 3u; ++k) {
                    int rel_t = (int)chunk_len - 3 + (int)k;
                    unsigned short b;
                    if (rel_t < 0) {
                        if (first_chunk) {
                            unsigned int slot = gdn_5l_wrap_sub(conv_write, (unsigned int)(-rel_t), conv_ring_slots);
                            b = gdn_5l_f32_to_bf16(cr_ptr[slot * conv_dim + c]);
                        } else {
                            b = window_plane[kind][3 + rel_t][idx];
                        }
                    } else {
                        b = gdn_5l_f32_to_bf16(
                            x_ptr[(chunk_base + (unsigned int)rel_t) * conv_dim + c]
                        );
                    }
                    window_plane[kind][k][idx] = b;
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void gdn_5l_recur_pass(
    float* __restrict__ arena,
    const GdnLayerDesc5l* __restrict__ desc,
    unsigned int hi,
    unsigned int nv,
    unsigned int ring_slots,
    unsigned int has_pad,
    unsigned int chunk_base,
    unsigned int chunk_len,
    bool first_chunk,
    bool final_chunk,
    const unsigned int (*conv_plane)[GDN_5L_CHUNK][GDN_MAX_N / 2u],
    const float (*scalars)[GDN_5L_CHUNK],
    const int* __restrict__ flag_sh
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int n = GDN_MAX_N;
    unsigned int hs_n = nv * n;
    float scale = rsqrtf((float)n);

    unsigned int replay_start = (unsigned int)flag_sh[1];
    unsigned int replay_count = (unsigned int)flag_sh[2];
    unsigned int write_start  = (unsigned int)flag_sh[3];
    unsigned int flush_flag   = (unsigned int)flag_sh[4];

    unsigned long long state_base = desc->state_off + (unsigned long long)hi * (n * n);
    float* state_ptr = arena + state_base;
    float* ring_ptr = arena + desc->ring_off;
    float* dst_ptr = arena + desc->dst_off;
    unsigned int slot_stride = 2u * hs_n + nv;
    bool state_vec4 = ((state_base & 3ull) == 0ull);

    unsigned int r_g = lane >> 2u;
    unsigned int ql = lane & 3u;

    const volatile unsigned int* conv_k_v = reinterpret_cast<const volatile unsigned int*>(conv_plane[1]);
    const volatile unsigned int* conv_q_v = reinterpret_cast<const volatile unsigned int*>(conv_plane[0]);
    const volatile unsigned int* conv_v_v = reinterpret_cast<const volatile unsigned int*>(conv_plane[2]);

    #pragma nounroll
    for (unsigned int pass = 0u; pass < 4u; ++pass) {
        unsigned int col_base = pass * 32u + warp * 4u;
        unsigned int col = col_base + ql;
        float s_col[16];

        #pragma unroll
        for (unsigned int blk = 0u; blk < 4u; ++blk) {
            unsigned int ld_row = blk * 32u + lane;
            const float* sp = state_ptr + ld_row * n + col_base;
            float c0, c1, c2, c3;
            if (state_vec4) {
                float4 fv = *reinterpret_cast<const float4*>(sp);
                c0 = fv.x; c1 = fv.y; c2 = fv.z; c3 = fv.w;
            } else {
                c0 = sp[0]; c1 = sp[1]; c2 = sp[2]; c3 = sp[3];
            }
            gdn_5l_xpose_4x4(c0, c1, c2, c3, ql);
            s_col[blk * 4u + 0u] = c0;
            s_col[blk * 4u + 1u] = c1;
            s_col[blk * 4u + 2u] = c2;
            s_col[blk * 4u + 3u] = c3;
        }

        if (first_chunk) {
            for (unsigned int p = 0u; p < replay_count; ++p) {
                unsigned int slot = gdn_5l_wrap_add_fast(replay_start, p, ring_slots);
                const float* slot_p = ring_ptr + slot * slot_stride;
                float g_exp = slot_p[2u * hs_n + hi];
                float delta_c = slot_p[hs_n + hi * n + col];
                const float* k_slot = slot_p + hi * n;
                #pragma unroll
                for (unsigned int blk = 0u; blk < 4u; ++blk) {
                    unsigned int r0 = blk * 32u + r_g * 4u;
                    #pragma unroll
                    for (unsigned int sub = 0u; sub < 4u; ++sub) {
                        s_col[blk * 4u + sub] = fmaf(
                            k_slot[r0 + sub], delta_c, s_col[blk * 4u + sub] * g_exp
                        );
                    }
                }
            }
            if (flush_flag != 0u) {
                #pragma unroll
                for (unsigned int blk = 0u; blk < 4u; ++blk) {
                    unsigned int st_row = blk * 32u + lane;
                    float c0 = s_col[blk * 4u + 0u];
                    float c1 = s_col[blk * 4u + 1u];
                    float c2 = s_col[blk * 4u + 2u];
                    float c3 = s_col[blk * 4u + 3u];
                    gdn_5l_xpose_4x4(c0, c1, c2, c3, ql);
                    float* sp = state_ptr + st_row * n + col_base;
                    if (state_vec4) {
                        *reinterpret_cast<float4*>(sp) = make_float4(c0, c1, c2, c3);
                    } else {
                        sp[0] = c0; sp[1] = c1; sp[2] = c2; sp[3] = c3;
                    }
                }
            }
        }

        for (unsigned int tt = 0u; tt < chunk_len; ++tt) {
            unsigned int ti = chunk_base + tt;
            if (has_pad != 0u && scalars[2][tt] < 0.5f) {
                if (r_g == 0u) {
                    dst_ptr[ti * hs_n + hi * n + col] = 0.0f;
                }
                continue;
            }
            float g_exp = scalars[0][tt];
            float beta_t = scalars[1][tt];
            unsigned int row_off = tt * (GDN_MAX_N / 2u);
            float sk = 0.0f;
            #pragma unroll
            for (unsigned int blk = 0u; blk < 4u; ++blk) {
                unsigned int w0 = row_off + (blk * 16u) + (r_g * 2u);
                float k0, k1, k2, k3;
                gdn_5l_unpack_bf16x2(conv_k_v[w0 + 0u], k0, k1);
                gdn_5l_unpack_bf16x2(conv_k_v[w0 + 1u], k2, k3);
                s_col[blk * 4u + 0u] *= g_exp;
                s_col[blk * 4u + 1u] *= g_exp;
                s_col[blk * 4u + 2u] *= g_exp;
                s_col[blk * 4u + 3u] *= g_exp;
                sk = fmaf(s_col[blk * 4u + 0u], k0, sk);
                sk = fmaf(s_col[blk * 4u + 1u], k1, sk);
                sk = fmaf(s_col[blk * 4u + 2u], k2, sk);
                sk = fmaf(s_col[blk * 4u + 3u], k3, sk);
            }
            sk += gdn_5l_shfl_xor<4>(sk);
            sk += gdn_5l_shfl_xor<8>(sk);
            sk += gdn_5l_shfl_xor<16>(sk);

            unsigned int v_pair = conv_v_v[row_off + (col >> 1u)];
            float v_val = __uint_as_float(((col & 1u) ? (v_pair >> 16u) : (v_pair & 0xFFFFu)) << 16u);
            float delta = (v_val - sk) * beta_t;
            float q_acc = 0.0f;
            #pragma unroll
            for (unsigned int blk = 0u; blk < 4u; ++blk) {
                unsigned int w0 = row_off + (blk * 16u) + (r_g * 2u);
                float k0, k1, k2, k3;
                float q0, q1, q2, q3;
                gdn_5l_unpack_bf16x2(conv_k_v[w0 + 0u], k0, k1);
                gdn_5l_unpack_bf16x2(conv_k_v[w0 + 1u], k2, k3);
                gdn_5l_unpack_bf16x2(conv_q_v[w0 + 0u], q0, q1);
                gdn_5l_unpack_bf16x2(conv_q_v[w0 + 1u], q2, q3);
                s_col[blk * 4u + 0u] = fmaf(k0, delta, s_col[blk * 4u + 0u]);
                s_col[blk * 4u + 1u] = fmaf(k1, delta, s_col[blk * 4u + 1u]);
                s_col[blk * 4u + 2u] = fmaf(k2, delta, s_col[blk * 4u + 2u]);
                s_col[blk * 4u + 3u] = fmaf(k3, delta, s_col[blk * 4u + 3u]);
                q_acc = fmaf(s_col[blk * 4u + 0u], q0, q_acc);
                q_acc = fmaf(s_col[blk * 4u + 1u], q1, q_acc);
                q_acc = fmaf(s_col[blk * 4u + 2u], q2, q_acc);
                q_acc = fmaf(s_col[blk * 4u + 3u], q3, q_acc);
            }
            q_acc += gdn_5l_shfl_xor<4>(q_acc);
            q_acc += gdn_5l_shfl_xor<8>(q_acc);
            q_acc += gdn_5l_shfl_xor<16>(q_acc);

            unsigned int w_slot = gdn_5l_wrap_add_fast(write_start, ti, ring_slots);
            float* w_ptr = ring_ptr + w_slot * slot_stride;
            if (r_g == 0u) {
                w_ptr[hs_n + hi * n + col] = delta;
                dst_ptr[ti * hs_n + hi * n + col] = q_acc * scale;
            }
            if (pass == 0u && warp < 4u) {
                unsigned int w_idx = warp * 16u + (lane >> 1u);
                unsigned int kp = conv_k_v[row_off + w_idx];
                float kv = __uint_as_float(((lane & 1u) ? (kp >> 16u) : (kp & 0xFFFFu)) << 16u);
                w_ptr[hi * n + warp * 32u + lane] = kv;
                if (tid == 0u) {
                    w_ptr[2u * hs_n + hi] = g_exp;
                }
            }
        }

        if (!final_chunk) {
            #pragma unroll
            for (unsigned int blk = 0u; blk < 4u; ++blk) {
                unsigned int st_row = blk * 32u + lane;
                float c0 = s_col[blk * 4u + 0u];
                float c1 = s_col[blk * 4u + 1u];
                float c2 = s_col[blk * 4u + 2u];
                float c3 = s_col[blk * 4u + 3u];
                gdn_5l_xpose_4x4(c0, c1, c2, c3, ql);
                float* sp = state_ptr + st_row * n + col_base;
                if (state_vec4) {
                    *reinterpret_cast<float4*>(sp) = make_float4(c0, c1, c2, c3);
                } else {
                    sp[0] = c0; sp[1] = c1; sp[2] = c2; sp[3] = c3;
                }
            }
        }
    }
}

// Persistent 1-to-5-layer fused Conv1dRing + GdnPrep + GatedDeltaNetLazy (`s <= 4`, `k == 4`, `state == 128`).
// Modeled on Ciru-CROWN `@gdn_commit_fused_5l`:
//   - Persistent work-stealing over `n_layers * nv` (layer, v_head) items (`1 <= n_layers <= 5`)
//   - 4 passes x 32 cols with zero-LDS 4x4 XOR quad-transpose (`gdn_5l_xpose_4x4`)
//   - Atomic K/Q conv arrival counter (`counters_byte_off`, n_layers * nk int32)
//   - Compact bf16 LDS (`5,472 B`), 95 VGPRs and 0 spills
// Grid: (min(n_layers * nv, 4 * CU_count), 1, 1), Block: (256, 1, 1).
#if defined(__HIP_DEVICE_COMPILE__)
#define GDN_5L_WAVES_ATTR __attribute__((amdgpu_flat_work_group_size(256, 256))) __attribute__((amdgpu_waves_per_eu(16, 16)))
#else
#define GDN_5L_WAVES_ATTR __launch_bounds__(256, 4)
#endif
extern "C" __global__ void GDN_5L_WAVES_ATTR qwen4_gdn_lazy_fused3_5l(
    float* arena,
    unsigned long long layer_descs_byte_off,
    unsigned long long counters_byte_off,
    unsigned int n_layers,
    unsigned int seq,
    unsigned int nk,
    unsigned int nv,
    unsigned int conv_ring_slots,
    unsigned int ring_slots,
    unsigned int has_pad,
    float eps
) {
    // 3*4*64*4 (3,072 B) + 3*3*128*2 (2,304 B) + 4*4*4 (64 B) + 8*4 (32 B) = 5,472 B LDS
    __shared__ __attribute__((aligned(16))) unsigned int conv_plane[3][GDN_5L_CHUNK][GDN_MAX_N / 2u];
    __shared__ __attribute__((aligned(16))) unsigned short window_plane[3][3][GDN_MAX_N];
    __shared__ __attribute__((aligned(16))) float scalars[4][GDN_5L_CHUNK];
    __shared__ __attribute__((aligned(16))) int flag_sh[8];

    if (n_layers == 0u || n_layers > GDN_5L_LAYERS || seq == 0u || seq > GDN_5L_CHUNK) return;
    if (nv == 0u || nk == 0u || (nv % nk) != 0u) return;
    if (conv_ring_slots == 0u || ring_slots == 0u || blockDim.x != 256u) return;

    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const GdnLayerDesc5l* descs = reinterpret_cast<const GdnLayerDesc5l*>(base + layer_descs_byte_off);
    int* counters = reinterpret_cast<int*>(base + counters_byte_off);

    unsigned int total_work = n_layers * nv;
    for (unsigned int work = blockIdx.x; work < total_work; work += gridDim.x) {
        unsigned int li = work / nv;
        unsigned int hi = work % nv;
        unsigned int kh = hi % nk;
        const GdnLayerDesc5l* desc = descs + li;

        if (threadIdx.x < 5u) {
            unsigned long long ctrl_off = desc->ctrl_off;
            flag_sh[1u + threadIdx.x] = (int)(unsigned int)arena[ctrl_off + threadIdx.x];
        }
        __syncthreads();

        for (unsigned int chunk_base = 0u; chunk_base < seq; chunk_base += GDN_5L_CHUNK) {
            unsigned int rem = seq - chunk_base;
            unsigned int chunk_len = (rem < GDN_5L_CHUNK) ? rem : GDN_5L_CHUNK;
            bool first_chunk = (chunk_base == 0u);
            bool final_chunk = (chunk_base + chunk_len >= seq);

            gdn_5l_conv_chunk(
                arena, desc, li, hi, kh, nk, nv, conv_ring_slots, has_pad, eps,
                chunk_base, chunk_len, seq, first_chunk, final_chunk,
                counters, conv_plane, window_plane, scalars, flag_sh
            );

            gdn_5l_recur_pass(
                arena, desc, hi, nv, ring_slots, has_pad,
                chunk_base, chunk_len, first_chunk, final_chunk,
                conv_plane, scalars, flag_sh
            );
            __syncthreads();
        }
    }
}
