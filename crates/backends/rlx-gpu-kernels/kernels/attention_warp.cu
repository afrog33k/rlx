// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Warp-per-row online-softmax SDPA — drop-in replacement for `attention_row`
// (identical parameter list, identical math, same mask kinds and strides).
//
// `attention_row` assigns ONE THREAD per (batch, head, q_row). At decode
// seq_q == 1 and batch == 1, so the whole kernel runs with `heads` live
// threads — one partially-filled warp on one SM. It also declares
// `q_reg[MAX_HEAD_DIM]` / `o_acc[MAX_HEAD_DIM]` indexed by the runtime
// `head_dim`, which cannot be promoted to registers and spills to local
// memory (4096 B/thread at MAX_HEAD_DIM 512).
//
// This kernel assigns one 32-lane GROUP per (batch, head, q_row): lane `t`
// owns head-dim elements `t, t+32, t+64, ...`, so the per-row accumulators
// are `ceil(head_dim/32)` registers per lane (local memory = 0) and the
// Q·K dot product becomes a shuffle tree reduction. Row count is unchanged,
// but each row now has 32x the lanes, and the reduction is pairwise rather
// than a serial sum (slightly MORE accurate — cf. the tree-reduction work in
// the wgpu norms).
//
// Wave portability: AMD wavefronts are 64 lanes on gfx9 and 32 on gfx10+.
// The reduction is therefore an explicit width-32 sub-group shuffle and rows
// are indexed by 32-lane group, so a 64-wide wavefront simply carries two
// independent rows. Do not replace the `32` width argument with `warpSize`.
//
// Mask kinds: 0=None 1=Causal 2=Custom (binary) 3=SlidingWindow 4=Bias (additive)

#define RLX_ATTN_WARP_MAX_HEAD_DIM 512
#define RLX_ATTN_LANES 32

// Cross-lane butterfly step, restricted to a 32-lane sub-group on both stacks.
// CUDA's variant takes a participation mask; HIP's classic `__shfl_xor` exists
// on every ROCm version and takes the same trailing `width`. The explicit width
// is what makes this correct on 64-lane wavefronts — see the header note.
//
// NOTE: shuffles also appear in `layer_norm_backward.cu` and `attention_bwd.cu`
// (same width-32 macro, outside the HIP-CPU TU). `reduce.cu` avoids
// them deliberately so it stays valid under HIP-CPU, whose wavefront semantics
// differ; `attention_row.cu` (and therefore this drop-in) is not part of the
// HIP-CPU validation TU in `rlx-cuda/cpp/cpu_dispatch.cpp`, so the shuffle is
// safe here. If this kernel is ever added to that TU, replace the butterfly
// with a shared-memory tree first.
#if defined(__HIP_DEVICE_COMPILE__)
#define RLX_ATTN_SHFL_XOR(v, m) __shfl_xor((v), (m), RLX_ATTN_LANES)
#else
#define RLX_ATTN_SHFL_XOR(v, m)                                                \
    __shfl_xor_sync(0xffffffffu, (v), (m), RLX_ATTN_LANES)
#endif

// `EPL` (elements per lane) is a compile-time constant so `q_reg`/`o_acc`
// unroll into registers. The launcher passes a runtime `head_dim`; the entry
// point below switches once (grid-uniform, so no divergence) into the
// specialisation that covers it.
template <int EPL>
__device__ __forceinline__ void rlx_attention_warp_partial(
    float* arena,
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
    unsigned int kv_prefix_len,
    unsigned int row,
    unsigned int lane,
    unsigned int s_begin,
    unsigned int s_end,
    float (&o_acc)[EPL],
    float& m_out,
    float& l_out,
    unsigned int& o_base_out
) {
    unsigned int qi = row % seq_q;
    unsigned int q1 = row / seq_q;
    unsigned int h = q1 % heads;
    unsigned int b = q1 / heads;

    // Absolute query position for causal / sliding-window masking. During
    // incremental decode seq_q < seq_k (the query sits after the cached KV),
    // so causality must compare against qi + (seq_k - seq_q), not the local qi.
    unsigned int q_pos = (seq_k >= seq_q) ? (qi + (seq_k - seq_q)) : qi;

    unsigned int mask_partial = mask_off
        + b * mask_batch_stride
        + h * mask_head_stride
        + qi * seq_q_stride;

    unsigned int q_base = q_off
        + b * q_batch_stride
        + h * q_head_stride
        + qi * q_seq_stride;
    unsigned int kvh = (kv_group_size > 1u)
        ? (((kv_group_size & (kv_group_size - 1u)) == 0u)
            ? (h >> (__ffs((int)kv_group_size) - 1))
            : (h / kv_group_size))
        : h;
    unsigned int k_bh = (kv_prefix_len == 0u)
        ? (k_off + b * k_batch_stride + kvh * k_head_stride)
        : (k_off + b * ((seq_k - kv_prefix_len) * k_seq_stride) + kvh * k_head_stride);
    unsigned int v_bh = (kv_prefix_len == 0u)
        ? (v_off + b * v_batch_stride + kvh * v_head_stride)
        : (v_off + b * ((seq_k - kv_prefix_len) * v_seq_stride) + kvh * v_head_stride);
    unsigned int k_prefix_bh = (kv_prefix_len == 0u)
        ? 0u
        : (k_prefix_off + b * (kv_prefix_len * k_seq_stride) + kvh * k_head_stride);
    unsigned int v_prefix_bh = (kv_prefix_len == 0u)
        ? 0u
        : (v_prefix_off + b * (kv_prefix_len * v_seq_stride) + kvh * v_head_stride);
    unsigned int o_base = out_off
        + b * o_batch_stride
        + h * o_head_stride
        + qi * o_seq_stride;

    // Lane-strided ownership of the head-dim axis. `head_dim` need not be a
    // multiple of 32; out-of-range slots hold 0 and are never stored back.
    float q_reg[EPL];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        unsigned int d = (unsigned int)e * RLX_ATTN_LANES + lane;
        q_reg[e] = (d < head_dim) ? arena[q_base + d] : 0.0f;
        o_acc[e] = 0.0f;
    }

    float m = -3.4e38f;
    float l = 0.0f;

    unsigned int eff_begin = s_begin;
    unsigned int eff_end = s_end;
    if (mask_kind == 1u) {
        if (q_pos + 1u < eff_end) eff_end = q_pos + 1u;
    } else if (mask_kind == 3u) {
        unsigned int win_start = (q_pos > window) ? (q_pos - window) : 0u;
        if (win_start > eff_begin) eff_begin = win_start;
        if (q_pos + 1u < eff_end) eff_end = q_pos + 1u;
    }

    for (unsigned int s = eff_begin; s < eff_end; ++s) {
        float bias_val = 0.0f;
        if (mask_kind == 2u) {
            if (arena[mask_partial + s * seq_k_stride] < 0.5f) {
                continue;
            }
        } else if (mask_kind == 4u) {
            bias_val = arena[mask_partial + s * seq_k_stride];
            if (bias_val <= -1.0e20f) {
                continue;
            }
        }
        unsigned int k_base = (kv_prefix_len == 0u || s < kv_prefix_len)
            ? ((kv_prefix_len == 0u ? k_bh : k_prefix_bh) + s * k_seq_stride)
            : (k_bh + (s - kv_prefix_len) * k_seq_stride);
        float part = 0.0f;
        #pragma unroll
        for (int e = 0; e < EPL; ++e) {
            unsigned int d = (unsigned int)e * RLX_ATTN_LANES + lane;
            if (d < head_dim) { part += q_reg[e] * arena[k_base + d]; }
        }
        // Width-32 butterfly: every lane ends up with the full dot product.
        #pragma unroll
        for (int off = RLX_ATTN_LANES / 2; off > 0; off >>= 1) {
            part += RLX_ATTN_SHFL_XOR(part, off);
        }

        float score = part * scale;
        // Gemma 2 attention logit soft-cap (pre-mask so the -inf sentinel survives).
        if (softcap > 0.0f) { score = softcap * tanhf(score / softcap); }
        if (mask_kind == 4u) {
            // Additive bias mask (e.g. ALiBi / block-diagonal window bias):
            // the mask carries additive values added to the score pre-softmax
            // — NOT a 0/1 indicator.
            score += bias_val;
        }

        float m_new = fmaxf(m, score);
        float e_old = (m <= -1e30f) ? 0.0f : expf(m - m_new);
        float e_cur = (score <= -1e30f) ? 0.0f : expf(score - m_new);
        l = e_old * l + e_cur;
        unsigned int v_base = (kv_prefix_len == 0u || s < kv_prefix_len)
            ? ((kv_prefix_len == 0u ? v_bh : v_prefix_bh) + s * v_seq_stride)
            : (v_bh + (s - kv_prefix_len) * v_seq_stride);
        #pragma unroll
        for (int e = 0; e < EPL; ++e) {
            unsigned int d = (unsigned int)e * RLX_ATTN_LANES + lane;
            float vv = (d < head_dim) ? arena[v_base + d] : 0.0f;
            o_acc[e] = e_old * o_acc[e] + e_cur * vv;
        }
        m = m_new;
    }

    m_out = m;
    l_out = l;
    o_base_out = o_base;
}

// The whole key range for one row, normalised and stored.
template <int EPL>
__device__ __forceinline__ void rlx_attention_warp_row(
    float* arena, unsigned int heads, unsigned int seq_q, unsigned int seq_k,
    unsigned int head_dim, unsigned int q_off, unsigned int k_off,
    unsigned int v_off, unsigned int out_off, unsigned int mask_off,
    unsigned int mask_kind, float scale, unsigned int window,
    unsigned int seq_q_stride, unsigned int seq_k_stride,
    unsigned int mask_batch_stride, unsigned int mask_head_stride,
    unsigned int q_batch_stride, unsigned int q_head_stride,
    unsigned int q_seq_stride, unsigned int k_batch_stride,
    unsigned int k_head_stride, unsigned int k_seq_stride,
    unsigned int v_batch_stride, unsigned int v_head_stride,
    unsigned int v_seq_stride, unsigned int o_batch_stride,
    unsigned int o_head_stride, unsigned int o_seq_stride, float softcap,
    unsigned int kv_group_size, unsigned int k_prefix_off,
    unsigned int v_prefix_off, unsigned int kv_prefix_len,
    unsigned int row, unsigned int lane
) {
    float o_acc[EPL];
    float m, l;
    unsigned int o_base;
    rlx_attention_warp_partial<EPL>(
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,
        o_head_stride, o_seq_stride, softcap, kv_group_size,
        k_prefix_off, v_prefix_off, kv_prefix_len, row, lane, 0u, seq_k,
        o_acc, m, l, o_base);
    float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        unsigned int d = (unsigned int)e * RLX_ATTN_LANES + lane;
        if (d < head_dim) { arena[o_base + d] = o_acc[e] * inv_l; }
    }
}

// Split-KV variant for decode. With seq_q == 1 the row count is only
// `batch * heads`, so one group per row leaves most lanes idle while each
// group walks the whole cache serially. Here one BLOCK serves one row: its
// `blockDim.x / 32` groups each take a contiguous slice of seq_k, then the
// partial (max, sum, acc) states are merged in shared memory with the usual
// log-sum-exp rescale. Single launch, no arena scratch, so it is safe inside
// a captured graph. Same parameter list as `attention_warp`.
//
// Dynamic shared memory: `groups * (2 + 32 * EPL)` floats, where EPL is the
// specialisation picked for head_dim (the launcher sizes it with the same
// rule as the switch below).
template <int EPL>
__device__ __forceinline__ void rlx_attention_warp_split_row(
    float* arena, unsigned int heads, unsigned int seq_q, unsigned int seq_k,
    unsigned int head_dim, unsigned int q_off, unsigned int k_off,
    unsigned int v_off, unsigned int out_off, unsigned int mask_off,
    unsigned int mask_kind, float scale, unsigned int window,
    unsigned int seq_q_stride, unsigned int seq_k_stride,
    unsigned int mask_batch_stride, unsigned int mask_head_stride,
    unsigned int q_batch_stride, unsigned int q_head_stride,
    unsigned int q_seq_stride, unsigned int k_batch_stride,
    unsigned int k_head_stride, unsigned int k_seq_stride,
    unsigned int v_batch_stride, unsigned int v_head_stride,
    unsigned int v_seq_stride, unsigned int o_batch_stride,
    unsigned int o_head_stride, unsigned int o_seq_stride, float softcap,
    unsigned int kv_group_size, unsigned int k_prefix_off,
    unsigned int v_prefix_off, unsigned int kv_prefix_len,
    unsigned int row, unsigned int group,
    unsigned int lane, unsigned int groups, float* smem
) {
    const unsigned int width = (unsigned int)EPL * RLX_ATTN_LANES;
    unsigned int chunk = (seq_k + groups - 1) / groups;
    unsigned int s_begin = min(group * chunk, seq_k);
    unsigned int s_end = min(s_begin + chunk, seq_k);

    float o_acc[EPL];
    float m, l;
    unsigned int o_base;
    rlx_attention_warp_partial<EPL>(
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,
        o_head_stride, o_seq_stride, softcap, kv_group_size,
        k_prefix_off, v_prefix_off, kv_prefix_len, row, lane,
        s_begin, s_end, o_acc, m, l, o_base);

    float* s_m = smem;
    float* s_l = smem + groups;
    float* s_o = smem + 2 * groups;
    if (lane == 0) { s_m[group] = m; s_l[group] = l; }
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        s_o[group * width + (unsigned int)e * RLX_ATTN_LANES + lane] = o_acc[e];
    }
    __syncthreads();

    // Every thread computes the shared max and denominator (cheap: `groups`
    // terms), then the block covers head_dim with a block-strided loop.
    float m_all = -3.4e38f;
    for (unsigned int g = 0; g < groups; ++g) { m_all = fmaxf(m_all, s_m[g]); }
    float l_all = 0.0f;
    for (unsigned int g = 0; g < groups; ++g) {
        float w = (s_m[g] <= -1e30f) ? 0.0f : expf(s_m[g] - m_all);
        l_all += w * s_l[g];
    }
    float inv_l = (l_all > 0.0f) ? 1.0f / l_all : 0.0f;
    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int g = 0; g < groups; ++g) {
            float w = (s_m[g] <= -1e30f) ? 0.0f : expf(s_m[g] - m_all);
            acc += w * s_o[g * width + d];
        }
        arena[o_base + d] = acc * inv_l;
    }
}

// Parameter list is byte-for-byte identical to `attention_row` so the two are
// interchangeable at the launch site.
extern "C" __global__ void attention_warp(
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
    unsigned int softcap_bits
) {
    if (head_dim > RLX_ATTN_WARP_MAX_HEAD_DIM) return;
    float scale = __int_as_float((int)scale_bits);
    float softcap = __int_as_float((int)softcap_bits);

    // One 32-lane group per query row. Groups are carved from threadIdx.x, not
    // from the hardware wavefront, so this is identical on wave32 and wave64.
    unsigned int group = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;
    unsigned int groups_per_block = blockDim.x / RLX_ATTN_LANES;
    unsigned int row = blockIdx.x * groups_per_block + group;
    unsigned int total = batch * heads * seq_q;
    // Warp-uniform: every lane of a group takes the same branch, so the
    // shuffle reduction below always has its full 32-lane cohort.
    if (row >= total) return;

#define RLX_ATTN_WARP_CALL(EPL_)                                               \
    rlx_attention_warp_row<EPL_>(                                              \
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,    \
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,        \
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,    \
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,             \
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,           \
        o_head_stride, o_seq_stride, softcap, 1u, 0u, 0u, 0u, row, lane)

    if (head_dim <= 32u)       { RLX_ATTN_WARP_CALL(1); }
    else if (head_dim <= 64u)  { RLX_ATTN_WARP_CALL(2); }
    else if (head_dim <= 128u) { RLX_ATTN_WARP_CALL(4); }
    else if (head_dim <= 256u) { RLX_ATTN_WARP_CALL(8); }
    else                       { RLX_ATTN_WARP_CALL(16); }

#undef RLX_ATTN_WARP_CALL
}

// 16 groups max: 1024-thread blocks run out of registers at EPL >= 4.
extern "C" __global__ void __launch_bounds__(512) attention_warp_split(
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
    unsigned int softcap_bits
) {
    extern __shared__ float rlx_attn_split_smem[];
    if (head_dim > RLX_ATTN_WARP_MAX_HEAD_DIM) return;
    float scale = __int_as_float((int)scale_bits);
    float softcap = __int_as_float((int)softcap_bits);

    // One block per query row; block-uniform, so __syncthreads is safe.
    unsigned int row = blockIdx.x;
    if (row >= batch * heads * seq_q) return;
    unsigned int group = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;
    unsigned int groups = blockDim.x / RLX_ATTN_LANES;

#define RLX_ATTN_SPLIT_CALL(EPL_)                                              \
    rlx_attention_warp_split_row<EPL_>(                                        \
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,    \
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,        \
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,    \
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,             \
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,           \
        o_head_stride, o_seq_stride, softcap, 1u, 0u, 0u, 0u, row, group, lane, groups,    \
        rlx_attn_split_smem)

    if (head_dim <= 32u)       { RLX_ATTN_SPLIT_CALL(1); }
    else if (head_dim <= 64u)  { RLX_ATTN_SPLIT_CALL(2); }
    else if (head_dim <= 128u) { RLX_ATTN_SPLIT_CALL(4); }
    else if (head_dim <= 256u) { RLX_ATTN_SPLIT_CALL(8); }
    else                       { RLX_ATTN_SPLIT_CALL(16); }

#undef RLX_ATTN_SPLIT_CALL
}


// Native GQA variant (`kv_group_size = heads / n_kv_heads`) avoiding repeat_kv copies.
extern "C" __global__ void attention_warp_gqa(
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
    if (head_dim > RLX_ATTN_WARP_MAX_HEAD_DIM) return;
    float scale = __int_as_float((int)scale_bits);
    float softcap = __int_as_float((int)softcap_bits);
    unsigned int group = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;
    unsigned int groups_per_block = blockDim.x / RLX_ATTN_LANES;
    unsigned int row = blockIdx.x * groups_per_block + group;
    unsigned int total = batch * heads * seq_q;
    if (row >= total) return;

#define RLX_ATTN_WARP_GQA_CALL(EPL_)                                           \
    rlx_attention_warp_row<EPL_>(                                              \
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,    \
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,        \
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,    \
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,             \
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,           \
        o_head_stride, o_seq_stride, softcap, kv_group_size,                   \
        k_prefix_off, v_prefix_off, kv_prefix_len, row, lane)

    if (head_dim <= 32u)       { RLX_ATTN_WARP_GQA_CALL(1); }
    else if (head_dim <= 64u)  { RLX_ATTN_WARP_GQA_CALL(2); }
    else if (head_dim <= 128u) { RLX_ATTN_WARP_GQA_CALL(4); }
    else if (head_dim <= 256u) { RLX_ATTN_WARP_GQA_CALL(8); }
    else                       { RLX_ATTN_WARP_GQA_CALL(16); }

#undef RLX_ATTN_WARP_GQA_CALL
}

extern "C" __global__ void __launch_bounds__(512) attention_warp_split_gqa(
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
    extern __shared__ float rlx_attn_split_smem[];
    if (head_dim > RLX_ATTN_WARP_MAX_HEAD_DIM) return;
    float scale = __int_as_float((int)scale_bits);
    float softcap = __int_as_float((int)softcap_bits);
    unsigned int row = blockIdx.x;
    if (row >= batch * heads * seq_q) return;
    unsigned int group = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;
    unsigned int groups = blockDim.x / RLX_ATTN_LANES;

#define RLX_ATTN_SPLIT_GQA_CALL(EPL_)                                          \
    rlx_attention_warp_split_row<EPL_>(                                        \
        arena, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off,    \
        mask_off, mask_kind, scale, window, seq_q_stride, seq_k_stride,        \
        mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride,    \
        q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride,             \
        v_batch_stride, v_head_stride, v_seq_stride, o_batch_stride,           \
        o_head_stride, o_seq_stride, softcap, kv_group_size,                   \
        k_prefix_off, v_prefix_off, kv_prefix_len, row, group, lane,           \
        groups, rlx_attn_split_smem)

    if (head_dim <= 32u)       { RLX_ATTN_SPLIT_GQA_CALL(1); }
    else if (head_dim <= 64u)  { RLX_ATTN_SPLIT_GQA_CALL(2); }
    else if (head_dim <= 128u) { RLX_ATTN_SPLIT_GQA_CALL(4); }
    else if (head_dim <= 256u) { RLX_ATTN_SPLIT_GQA_CALL(8); }
    else                       { RLX_ATTN_SPLIT_GQA_CALL(16); }

#undef RLX_ATTN_SPLIT_GQA_CALL
}

template <int EPL>
__device__ __forceinline__ void rlx_dflash_gqa_attn_splitk_body(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    unsigned int batch,
    unsigned int block_len,
    unsigned int past,
    unsigned int nh,
    unsigned int nkv,
    unsigned int dh,
    unsigned int split_k,
    unsigned int q_off,
    unsigned int pk_off,
    unsigned int pv_off,
    unsigned int bk_off,
    unsigned int bv_off,
    unsigned int mask_off,
    unsigned int row,
    unsigned int split,
    unsigned int wave,
    unsigned int lane,
    unsigned int waves,
    float* smem
) {
    unsigned int rows = batch * block_len * nh;
    unsigned int h = row % nh;
    unsigned int tmp = row / nh;
    unsigned int b = tmp / block_len;
    unsigned int kv_group = nh / nkv;
    unsigned int h_kv = h / kv_group;
    unsigned int total = past + block_len;

    const float* q_ptr = arena + q_off + (unsigned long long)row * dh;
    float q_reg[EPL];
    float o_acc[EPL];
    bool vec4_ok = ((EPL & 3) == 0)
        && ((dh & 3u) == 0u)
        && (((q_off | pk_off | pv_off | bk_off | bv_off) & 3u) == 0u);
    if (vec4_ok) {
        #pragma unroll
        for (int v = 0; v < EPL / 4; ++v) {
            unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
            int base = v * 4;
            if (d + 3u < dh) {
                float4 q4 = *reinterpret_cast<const float4*>(q_ptr + d);
                q_reg[base + 0] = q4.x;
                q_reg[base + 1] = q4.y;
                q_reg[base + 2] = q4.z;
                q_reg[base + 3] = q4.w;
            } else {
                q_reg[base + 0] = 0.0f;
                q_reg[base + 1] = 0.0f;
                q_reg[base + 2] = 0.0f;
                q_reg[base + 3] = 0.0f;
            }
            o_acc[base + 0] = 0.0f;
            o_acc[base + 1] = 0.0f;
            o_acc[base + 2] = 0.0f;
            o_acc[base + 3] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
            q_reg[i] = (d < dh) ? q_ptr[d] : 0.0f;
            o_acc[i] = 0.0f;
        }
    }

    float scale = rsqrtf((float)dh);
    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    unsigned int k_start = (total * split) / split_k;
    unsigned int k_end = (total * (split + 1u)) / split_k;
    unsigned long long mask_base = (unsigned long long)mask_off + (unsigned long long)b * total;
    unsigned long long pk_base = (unsigned long long)pk_off + (unsigned long long)b * past * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long pv_base = (unsigned long long)pv_off + (unsigned long long)b * past * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long bk_base = (unsigned long long)bk_off + (unsigned long long)b * block_len * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long bv_base = (unsigned long long)bv_off + (unsigned long long)b * block_len * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long kv_stride = (unsigned long long)nkv * dh;

    if (vec4_ok) {
        for (unsigned int k_pos = k_start + wave; k_pos < k_end; k_pos += waves) {
            if (arena[mask_base + k_pos] <= 0.5f) {
                continue;
            }
            const float* k_ptr;
            const float* v_ptr;
            if (k_pos < past) {
                k_ptr = arena + pk_base + (unsigned long long)k_pos * kv_stride;
                v_ptr = arena + pv_base + (unsigned long long)k_pos * kv_stride;
            } else {
                unsigned long long bp = (unsigned long long)(k_pos - past);
                k_ptr = arena + bk_base + bp * kv_stride;
                v_ptr = arena + bv_base + bp * kv_stride;
            }

            // Preload coalesced float4 K+V into registers ahead of online-softmax update.
            float k_reg[EPL];
            float v_reg[EPL];
            #pragma unroll
            for (int v = 0; v < EPL / 4; ++v) {
                unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                int base = v * 4;
                if (d + 3u < dh) {
                    float4 k4 = *reinterpret_cast<const float4*>(k_ptr + d);
                    float4 v4 = *reinterpret_cast<const float4*>(v_ptr + d);
                    k_reg[base + 0] = k4.x;
                    k_reg[base + 1] = k4.y;
                    k_reg[base + 2] = k4.z;
                    k_reg[base + 3] = k4.w;
                    v_reg[base + 0] = v4.x;
                    v_reg[base + 1] = v4.y;
                    v_reg[base + 2] = v4.z;
                    v_reg[base + 3] = v4.w;
                } else {
                    k_reg[base + 0] = 0.0f;
                    k_reg[base + 1] = 0.0f;
                    k_reg[base + 2] = 0.0f;
                    k_reg[base + 3] = 0.0f;
                    v_reg[base + 0] = 0.0f;
                    v_reg[base + 1] = 0.0f;
                    v_reg[base + 2] = 0.0f;
                    v_reg[base + 3] = 0.0f;
                }
            }

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                dot = fmaf(q_reg[i], k_reg[i], dot);
            }
            #pragma unroll
            for (int off = RLX_ATTN_LANES / 2; off > 0; off >>= 1) {
                dot += RLX_ATTN_SHFL_XOR(dot, off);
            }
            float sc = dot * scale;

            if (sc > m_w) {
                float alpha = (l_w > 0.0f) ? expf(m_w - sc) : 0.0f;
                l_w = l_w * alpha + 1.0f;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_acc[i] = fmaf(o_acc[i], alpha, v_reg[i]);
                }
                m_w = sc;
            } else {
                float p = expf(sc - m_w);
                l_w += p;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_acc[i] = fmaf(p, v_reg[i], o_acc[i]);
                }
            }
        }
    } else {
        for (unsigned int k_pos = k_start + wave; k_pos < k_end; k_pos += waves) {
            if (arena[mask_base + k_pos] <= 0.5f) {
                continue;
            }
            const float* k_ptr;
            const float* v_ptr;
            if (k_pos < past) {
                k_ptr = arena + pk_base + (unsigned long long)k_pos * kv_stride;
                v_ptr = arena + pv_base + (unsigned long long)k_pos * kv_stride;
            } else {
                unsigned long long bp = (unsigned long long)(k_pos - past);
                k_ptr = arena + bk_base + bp * kv_stride;
                v_ptr = arena + bv_base + bp * kv_stride;
            }

            float k_reg[EPL];
            float v_reg[EPL];
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                k_reg[i] = (d < dh) ? k_ptr[d] : 0.0f;
                v_reg[i] = (d < dh) ? v_ptr[d] : 0.0f;
            }

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                dot = fmaf(q_reg[i], k_reg[i], dot);
            }
            #pragma unroll
            for (int off = RLX_ATTN_LANES / 2; off > 0; off >>= 1) {
                dot += RLX_ATTN_SHFL_XOR(dot, off);
            }
            float sc = dot * scale;

            if (sc > m_w) {
                float alpha = (l_w > 0.0f) ? expf(m_w - sc) : 0.0f;
                l_w = l_w * alpha + 1.0f;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_acc[i] = fmaf(o_acc[i], alpha, v_reg[i]);
                }
                m_w = sc;
            } else {
                float p = expf(sc - m_w);
                l_w += p;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_acc[i] = fmaf(p, v_reg[i], o_acc[i]);
                }
            }
        }
    }

    float* s_o = smem;
    float* s_m = smem + waves * dh;
    float* s_l = s_m + waves;
    if (vec4_ok) {
        #pragma unroll
        for (int v = 0; v < EPL / 4; ++v) {
            unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
            int base = v * 4;
            if (d + 3u < dh) {
                *reinterpret_cast<float4*>(s_o + wave * dh + d) = make_float4(
                    o_acc[base + 0], o_acc[base + 1], o_acc[base + 2], o_acc[base + 3]
                );
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
            if (d < dh) {
                s_o[wave * dh + d] = o_acc[i];
            }
        }
    }
    if (lane == 0u) {
        s_m[wave] = m_w;
        s_l[wave] = l_w;
    }
    __syncthreads();

    if (wave == 0u) {
        float m_tot = -3.402823466e+38f;
        for (unsigned int w = 0u; w < waves; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_tot) {
                m_tot = s_m[w];
            }
        }
        float l_tot = 0.0f;
        float out_reg[EPL];
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            out_reg[i] = 0.0f;
        }
        if (vec4_ok) {
            for (unsigned int w = 0u; w < waves; ++w) {
                float lw = s_l[w];
                if (lw <= 0.0f) continue;
                float scale_w = expf(s_m[w] - m_tot);
                l_tot += lw * scale_w;
                #pragma unroll
                for (int v = 0; v < EPL / 4; ++v) {
                    unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                    int base = v * 4;
                    if (d + 3u < dh) {
                        float4 so = *reinterpret_cast<const float4*>(s_o + w * dh + d);
                        out_reg[base + 0] = fmaf(so.x, scale_w, out_reg[base + 0]);
                        out_reg[base + 1] = fmaf(so.y, scale_w, out_reg[base + 1]);
                        out_reg[base + 2] = fmaf(so.z, scale_w, out_reg[base + 2]);
                        out_reg[base + 3] = fmaf(so.w, scale_w, out_reg[base + 3]);
                    }
                }
            }

            unsigned long long part_idx = (unsigned long long)split * rows + row;
            float* o_part = scratch + part_idx * dh;
            #pragma unroll
            for (int v = 0; v < EPL / 4; ++v) {
                unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                int base = v * 4;
                if (d + 3u < dh) {
                    *reinterpret_cast<float4*>(o_part + d) = make_float4(
                        out_reg[base + 0], out_reg[base + 1], out_reg[base + 2], out_reg[base + 3]
                    );
                }
            }
            if (lane == 0u) {
                float* ml_part = scratch + (unsigned long long)split_k * rows * dh + part_idx * 2ull;
                ml_part[0] = m_tot;
                ml_part[1] = l_tot;
            }
        } else {
            for (unsigned int w = 0u; w < waves; ++w) {
                float lw = s_l[w];
                if (lw <= 0.0f) continue;
                float scale_w = expf(s_m[w] - m_tot);
                l_tot += lw * scale_w;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                    if (d < dh) {
                        out_reg[i] = fmaf(s_o[w * dh + d], scale_w, out_reg[i]);
                    }
                }
            }

            unsigned long long part_idx = (unsigned long long)split * rows + row;
            float* o_part = scratch + part_idx * dh;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                if (d < dh) {
                    o_part[d] = out_reg[i];
                }
            }
            if (lane == 0u) {
                float* ml_part = scratch + (unsigned long long)split_k * rows * dh + part_idx * 2ull;
                ml_part[0] = m_tot;
                ml_part[1] = l_tot;
            }
        }
    }
}

// Native split-K DFlash non-causal GQA attention over [past_k/v || blk_k/v] with padding mask.
// Grid: (batch * block * nh, split_k, 1), Block: (256, 1, 1).
extern "C" __global__ void dflash_gqa_attn_splitk(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    unsigned int batch,
    unsigned int block_len,
    unsigned int past,
    unsigned int nh,
    unsigned int nkv,
    unsigned int dh,
    unsigned int split_k,
    unsigned int q_off,
    unsigned int pk_off,
    unsigned int pv_off,
    unsigned int bk_off,
    unsigned int bv_off,
    unsigned int mask_off
) {
    extern __shared__ float dflash_attn_smem[];
    if (dh > RLX_ATTN_WARP_MAX_HEAD_DIM) return;
    unsigned int row = blockIdx.x;
    unsigned int split = blockIdx.y;
    unsigned int rows = batch * block_len * nh;
    if (row >= rows || split >= split_k) return;
    unsigned int wave = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;
    unsigned int waves = blockDim.x / RLX_ATTN_LANES;

#define RLX_DFLASH_GQA_CALL(EPL_)                                                  \
    rlx_dflash_gqa_attn_splitk_body<EPL_>(                                         \
        arena, scratch, batch, block_len, past, nh, nkv, dh, split_k,              \
        q_off, pk_off, pv_off, bk_off, bv_off, mask_off,                           \
        row, split, wave, lane, waves, dflash_attn_smem)

    if (dh <= 32u)       { RLX_DFLASH_GQA_CALL(1); }
    else if (dh <= 64u)  { RLX_DFLASH_GQA_CALL(2); }
    else if (dh <= 128u) { RLX_DFLASH_GQA_CALL(4); }
    else if (dh <= 256u) { RLX_DFLASH_GQA_CALL(8); }
    else                 { RLX_DFLASH_GQA_CALL(16); }

#undef RLX_DFLASH_GQA_CALL
}

// Combine split-K partials from `dflash_gqa_attn_splitk` into `arena + out_off`.
// Grid: (batch * block * nh, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void dflash_gqa_attn_combine(
    float* arena,
    const float* __restrict__ scratch,
    unsigned int rows,
    unsigned int dh,
    unsigned int split_k,
    unsigned int out_off
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const float* ml_base = scratch + (unsigned long long)split_k * rows * dh;

    float m_max = -3.402823466e+38f;
    for (unsigned int s = 0u; s < split_k; ++s) {
        unsigned long long part_idx = (unsigned long long)s * rows + row;
        float ms = ml_base[part_idx * 2ull];
        float ls = ml_base[part_idx * 2ull + 1ull];
        if (ls > 0.0f && ms > m_max) {
            m_max = ms;
        }
    }

    float l_tot = 0.0f;
    for (unsigned int s = 0u; s < split_k; ++s) {
        unsigned long long part_idx = (unsigned long long)s * rows + row;
        float ls = ml_base[part_idx * 2ull + 1ull];
        if (ls > 0.0f) {
            float ms = ml_base[part_idx * 2ull];
            l_tot += ls * expf(ms - m_max);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* out_row = arena + out_off + (unsigned long long)row * dh;
    for (unsigned int d = threadIdx.x; d < dh; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int s = 0u; s < split_k; ++s) {
            unsigned long long part_idx = (unsigned long long)s * rows + row;
            float ls = ml_base[part_idx * 2ull + 1ull];
            if (ls > 0.0f) {
                float ms = ml_base[part_idx * 2ull];
                acc = fmaf(scratch[part_idx * dh + d], expf(ms - m_max), acc);
            }
        }
        out_row[d] = acc * inv_l;
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
template <int EPL, int BLOCK_Q, int K_TILE>
__device__ __forceinline__ void rlx_dflash_gqa_attn_splitk_lds_body(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    unsigned int batch,
    unsigned int block_len,
    unsigned int past,
    unsigned int nh,
    unsigned int nkv,
    unsigned int dh,
    unsigned int split_k,
    unsigned int q_off,
    unsigned int pk_off,
    unsigned int pv_off,
    unsigned int bk_off,
    unsigned int bv_off,
    unsigned int mask_off,
    unsigned int b,
    unsigned int h_kv,
    unsigned int q_chunk,
    unsigned int split,
    unsigned int wave,
    unsigned int lane,
    _Float16* __restrict__ k_lds,
    _Float16* __restrict__ v_lds,
    unsigned int* __restrict__ valid_lds
) {

    unsigned int rows = batch * block_len * nh;
    unsigned int kv_group = nh / nkv;
    unsigned int q_base = q_chunk * (unsigned int)BLOCK_Q;
    unsigned int total = past + block_len;
    unsigned int k_start = (total * split) / split_k;
    unsigned int k_end = (total * (split + 1u)) / split_k;

    unsigned long long mask_base = (unsigned long long)mask_off + (unsigned long long)b * total;
    unsigned long long pk_base = (unsigned long long)pk_off + (unsigned long long)b * past * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long pv_base = (unsigned long long)pv_off + (unsigned long long)b * past * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long bk_base = (unsigned long long)bk_off + (unsigned long long)b * block_len * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long bv_base = (unsigned long long)bv_off + (unsigned long long)b * block_len * (nkv * dh) + (unsigned long long)h_kv * dh;
    unsigned long long kv_stride = (unsigned long long)nkv * dh;

    bool vec4_ok = ((EPL & 3) == 0)
        && ((dh & 3u) == 0u)
        && (((q_off | pk_off | pv_off | bk_off | bv_off) & 3u) == 0u);
    float scale = rsqrtf((float)dh);
    constexpr unsigned int LDS_STRIDE = (unsigned int)(EPL * 32);

    for (unsigned int h_base = 0u; h_base < kv_group; h_base += 8u) {
        unsigned int h_loc = h_base + wave;
        bool h_active = (h_loc < kv_group);
        unsigned int h = h_kv * kv_group + (h_active ? h_loc : 0u);

        float q_reg[BLOCK_Q][EPL];
        float o_acc[BLOCK_Q][EPL];
        float m_q[BLOCK_Q];
        float l_q[BLOCK_Q];

        #pragma unroll
        for (int q = 0; q < BLOCK_Q; ++q) {
            unsigned int qt = q_base + (unsigned int)q;
            bool q_ok = h_active && (qt < block_len);
            m_q[q] = -3.402823466e+38f;
            l_q[q] = 0.0f;
            const float* q_ptr = arena + q_off + (unsigned long long)(((b * block_len + (q_ok ? qt : 0u)) * nh) + h) * dh;
            if (vec4_ok) {
                #pragma unroll
                for (int v = 0; v < EPL / 4; ++v) {
                    unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                    int base = v * 4;
                    if (q_ok && (d + 3u < dh)) {
                        float4 q4 = *reinterpret_cast<const float4*>(q_ptr + d);
                        q_reg[q][base + 0] = q4.x;
                        q_reg[q][base + 1] = q4.y;
                        q_reg[q][base + 2] = q4.z;
                        q_reg[q][base + 3] = q4.w;
                    } else {
                        q_reg[q][base + 0] = 0.0f;
                        q_reg[q][base + 1] = 0.0f;
                        q_reg[q][base + 2] = 0.0f;
                        q_reg[q][base + 3] = 0.0f;
                    }
                    o_acc[q][base + 0] = 0.0f;
                    o_acc[q][base + 1] = 0.0f;
                    o_acc[q][base + 2] = 0.0f;
                    o_acc[q][base + 3] = 0.0f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                    q_reg[q][i] = (q_ok && d < dh) ? q_ptr[d] : 0.0f;
                    o_acc[q][i] = 0.0f;
                }
            }
        }

        for (unsigned int k_iter = k_start; k_iter < k_end; k_iter += (unsigned int)K_TILE) {
            // Cooperative LDS fill: up to K_TILE waves load 1 KV vector each per barrier.
            if (wave < (unsigned int)K_TILE) {
                unsigned int k_pos = k_iter + wave;
                bool k_valid = (k_pos < k_end) && (arena[mask_base + k_pos] > 0.5f);
                if (lane == 0u) {
                    valid_lds[wave] = k_valid ? 1u : 0u;
                }
                if (k_valid) {
                    const float* k_ptr;
                    const float* v_ptr;
                    if (k_pos < past) {
                        k_ptr = arena + pk_base + (unsigned long long)k_pos * kv_stride;
                        v_ptr = arena + pv_base + (unsigned long long)k_pos * kv_stride;
                    } else {
                        unsigned long long bp = (unsigned long long)(k_pos - past);
                        k_ptr = arena + bk_base + bp * kv_stride;
                        v_ptr = arena + bv_base + bp * kv_stride;
                    }
                    unsigned int lds_base = wave * LDS_STRIDE;
                    if (vec4_ok) {
                        #pragma unroll
                        for (int v = 0; v < EPL / 4; ++v) {
                            unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                            unsigned int lds_off = lds_base + (unsigned int)(v * 4) * RLX_ATTN_LANES + lane * 4u;
                            if (d + 3u < dh) {
                                float4 k4 = *reinterpret_cast<const float4*>(k_ptr + d);
                                float4 v4 = *reinterpret_cast<const float4*>(v_ptr + d);
                                k_lds[lds_off + 0u] = (_Float16)k4.x;
                                k_lds[lds_off + 1u] = (_Float16)k4.y;
                                k_lds[lds_off + 2u] = (_Float16)k4.z;
                                k_lds[lds_off + 3u] = (_Float16)k4.w;
                                v_lds[lds_off + 0u] = (_Float16)v4.x;
                                v_lds[lds_off + 1u] = (_Float16)v4.y;
                                v_lds[lds_off + 2u] = (_Float16)v4.z;
                                v_lds[lds_off + 3u] = (_Float16)v4.w;
                            } else {
                                k_lds[lds_off + 0u] = (_Float16)0.0f;
                                k_lds[lds_off + 1u] = (_Float16)0.0f;
                                k_lds[lds_off + 2u] = (_Float16)0.0f;
                                k_lds[lds_off + 3u] = (_Float16)0.0f;
                                v_lds[lds_off + 0u] = (_Float16)0.0f;
                                v_lds[lds_off + 1u] = (_Float16)0.0f;
                                v_lds[lds_off + 2u] = (_Float16)0.0f;
                                v_lds[lds_off + 3u] = (_Float16)0.0f;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < EPL; ++i) {
                            unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                            unsigned int lds_off = lds_base + (unsigned int)i * RLX_ATTN_LANES + lane;
                            k_lds[lds_off] = (d < dh) ? (_Float16)k_ptr[d] : (_Float16)0.0f;
                            v_lds[lds_off] = (d < dh) ? (_Float16)v_ptr[d] : (_Float16)0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            if (h_active) {
                for (unsigned int u = 0u; u < (unsigned int)K_TILE; ++u) {
                    if (valid_lds[u] == 0u) {
                        continue;
                    }
                    unsigned int lds_base = u * LDS_STRIDE;
                    float k_f[EPL];
                    float v_f[EPL];
                    if (vec4_ok) {
                        #pragma unroll
                        for (int v = 0; v < EPL / 4; ++v) {
                            int base = v * 4;
                            unsigned int lds_off = lds_base + (unsigned int)(v * 4) * RLX_ATTN_LANES + lane * 4u;
                            k_f[base + 0] = (float)k_lds[lds_off + 0u];
                            k_f[base + 1] = (float)k_lds[lds_off + 1u];
                            k_f[base + 2] = (float)k_lds[lds_off + 2u];
                            k_f[base + 3] = (float)k_lds[lds_off + 3u];
                            v_f[base + 0] = (float)v_lds[lds_off + 0u];
                            v_f[base + 1] = (float)v_lds[lds_off + 1u];
                            v_f[base + 2] = (float)v_lds[lds_off + 2u];
                            v_f[base + 3] = (float)v_lds[lds_off + 3u];
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < EPL; ++i) {
                            unsigned int lds_off = lds_base + (unsigned int)i * RLX_ATTN_LANES + lane;
                            k_f[i] = (float)k_lds[lds_off];
                            v_f[i] = (float)v_lds[lds_off];
                        }
                    }

                    #pragma unroll
                    for (int q = 0; q < BLOCK_Q; ++q) {
                        if (q_base + (unsigned int)q >= block_len) {
                            continue;
                        }
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < EPL; ++i) {
                            dot = fmaf(q_reg[q][i], k_f[i], dot);
                        }
                        #pragma unroll
                        for (int off = RLX_ATTN_LANES / 2; off > 0; off >>= 1) {
                            dot += RLX_ATTN_SHFL_XOR(dot, off);
                        }
                        float sc = dot * scale;
                        if (sc > m_q[q]) {
                            float cr = (l_q[q] > 0.0f) ? expf(m_q[q] - sc) : 0.0f;
                            l_q[q] = l_q[q] * cr + 1.0f;
                            #pragma unroll
                            for (int i = 0; i < EPL; ++i) {
                                o_acc[q][i] = fmaf(o_acc[q][i], cr, v_f[i]);
                            }
                            m_q[q] = sc;
                        } else {
                            float pw = expf(sc - m_q[q]);
                            l_q[q] += pw;
                            #pragma unroll
                            for (int i = 0; i < EPL; ++i) {
                                o_acc[q][i] = fmaf(pw, v_f[i], o_acc[q][i]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (h_active) {
            #pragma unroll
            for (int q = 0; q < BLOCK_Q; ++q) {
                unsigned int qt = q_base + (unsigned int)q;
                if (qt >= block_len) {
                    continue;
                }
                unsigned int row = ((b * block_len + qt) * nh) + h;
                unsigned long long part_idx = (unsigned long long)split * rows + row;
                float* o_part = scratch + part_idx * dh;
                if (vec4_ok) {
                    #pragma unroll
                    for (int v = 0; v < EPL / 4; ++v) {
                        unsigned int d = (lane + (unsigned int)v * RLX_ATTN_LANES) * 4u;
                        int base = v * 4;
                        if (d + 3u < dh) {
                            *reinterpret_cast<float4*>(o_part + d) = make_float4(
                                o_acc[q][base + 0], o_acc[q][base + 1], o_acc[q][base + 2], o_acc[q][base + 3]
                            );
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        unsigned int d = lane + (unsigned int)i * RLX_ATTN_LANES;
                        if (d < dh) {
                            o_part[d] = o_acc[q][i];
                        }
                    }
                }
                if (lane == 0u) {
                    float* ml_part = scratch + (unsigned long long)split_k * rows * dh + part_idx * 2ull;
                    ml_part[0] = m_q[q];
                    ml_part[1] = l_q[q];
                }
            }
        }
    }
}
#endif // __HIP_DEVICE_COMPILE__

// LDS KV-tiled GQA split-K DFlash attention (2 KB K + 2 KB V shared across 8 GQA Q heads,
// up to 8 block queries held in registers; writes partials compatible with `dflash_gqa_attn_combine`).
// Grid: (batch * q_chunks * nkv, split_k, 1), Block: (256, 1, 1) (8 Wave32 waves).
//   where q_chunks = (block_len + BLOCK_Q - 1) / BLOCK_Q,
//   BLOCK_Q = 8 for dh <= 128, 4 for dh <= 256, 2 for dh <= 512.
extern "C" __global__ void dflash_gqa_attn_splitk_lds(
    const float* __restrict__ arena,
    float* __restrict__ scratch,
    unsigned int batch,
    unsigned int block_len,
    unsigned int past,
    unsigned int nh,
    unsigned int nkv,
    unsigned int dh,
    unsigned int split_k,
    unsigned int q_off,
    unsigned int pk_off,
    unsigned int pv_off,
    unsigned int bk_off,
    unsigned int bv_off,
    unsigned int mask_off
) {
#if defined(__HIP_DEVICE_COMPILE__)
    // 2 KB K + 2 KB V LDS shared across up to 8 GQA Q heads + 32 B valid mask.
    __shared__ __attribute__((aligned(16))) _Float16 dflash_k_lds[1024];
    __shared__ __attribute__((aligned(16))) _Float16 dflash_v_lds[1024];
    __shared__ unsigned int dflash_valid_lds[8];

    if (dh > RLX_ATTN_WARP_MAX_HEAD_DIM || nkv == 0u || (nh % nkv) != 0u) return;
    unsigned int split = blockIdx.y;
    if (split >= split_k) return;

    unsigned int block_q = (dh <= 128u) ? 8u : ((dh <= 256u) ? 4u : 2u);
    unsigned int q_chunks = (block_len + block_q - 1u) / block_q;
    unsigned int total_x = batch * q_chunks * nkv;
    if (blockIdx.x >= total_x) return;

    unsigned int h_kv = blockIdx.x % nkv;
    unsigned int tmp = blockIdx.x / nkv;
    unsigned int q_chunk = tmp % q_chunks;
    unsigned int b = tmp / q_chunks;

    unsigned int wave = threadIdx.x / RLX_ATTN_LANES;
    unsigned int lane = threadIdx.x % RLX_ATTN_LANES;

#define RLX_DFLASH_LDS_CALL(EPL_, BQ_, KT_)                                        \
    rlx_dflash_gqa_attn_splitk_lds_body<EPL_, BQ_, KT_>(                           \
        arena, scratch, batch, block_len, past, nh, nkv, dh, split_k,              \
        q_off, pk_off, pv_off, bk_off, bv_off, mask_off,                           \
        b, h_kv, q_chunk, split, wave, lane,                                       \
        dflash_k_lds, dflash_v_lds, dflash_valid_lds)

    if (dh <= 32u)       { RLX_DFLASH_LDS_CALL(1, 8, 8); }
    else if (dh <= 64u)  { RLX_DFLASH_LDS_CALL(2, 8, 8); }
    else if (dh <= 128u) { RLX_DFLASH_LDS_CALL(4, 8, 8); }
    else if (dh <= 256u) { RLX_DFLASH_LDS_CALL(8, 4, 4); }
    else                 { RLX_DFLASH_LDS_CALL(16, 2, 2); }

#undef RLX_DFLASH_LDS_CALL
#else
    (void)arena; (void)scratch; (void)batch; (void)block_len; (void)past;
    (void)nh; (void)nkv; (void)dh; (void)split_k; (void)q_off;
    (void)pk_off; (void)pv_off; (void)bk_off; (void)bv_off; (void)mask_off;
#endif
}
