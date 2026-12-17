// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// GPU kernels for Qwen4 QSA long-context (cap > indexer_budget) and symmetric
// group-64 int8 KV cache storage with IEEE-f16 scales.
//
// Portability: compiled by hipRTC / hipcc (ROCm) and NVRTC (CUDA) with zero
// external headers. All warp reductions use explicit width-32 shuffles so
// wave32 (RDNA3.5/4) and wave64 (CDNA) behave identically.

#if defined(__HIP_DEVICE_COMPILE__)
#define QSA_SHFL_XOR(v, m) __shfl_xor((v), (m), 32)
#define QSA_SHFL_UP(v, d) __shfl_up((v), (d), 32)
#else
#define QSA_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m), 32)
#define QSA_SHFL_UP(v, d) __shfl_up_sync(0xffffffffu, (v), (d), 32)
#endif

#define QSA_MAX_IDX_DIM 256u
#define QSA_MAX_HEAD_DIM 512u
#define QSA_LANES 32u
#define QSA_SCORE_WARPS 4u
#define QSA_TOPK_T 256u

// IEEE-754 binary32 -> binary16 (round-to-nearest-even).
__device__ __forceinline__ unsigned short qsa_f32_to_f16_bits(float v) {
    unsigned int x = __float_as_uint(v);
    unsigned int sign = (x >> 16) & 0x8000u;
    unsigned int mant = x & 0x007fffffu;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)(sign | 0x7e00u | (mant >> 13));
    }
    if (exp >= 31) {
        return (unsigned short)(sign | 0x7c00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return (unsigned short)sign;
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        unsigned int lsb = (mant >> 13) & 1u;
        mant += 0x0fffu + lsb;
        return (unsigned short)(sign | (mant >> 13));
    }
    unsigned int lsb = (mant >> 13) & 1u;
    unsigned int rounded = mant + 0x0fffu + lsb;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        exp += 1;
        if (exp >= 31) {
            return (unsigned short)(sign | 0x7c00u);
        }
    }
    return (unsigned short)(sign | ((unsigned int)exp << 10) | (rounded >> 13));
}

// IEEE-754 binary16 -> binary32.
__device__ __forceinline__ float qsa_f16_bits_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        exp += 1u;
        mant &= 0x03ffu;
        unsigned int e32 = (exp + 112u) << 23;
        return __uint_as_float(sign | e32 | (mant << 13));
    }
    if (exp == 31u) {
        unsigned int payload = (mant != 0u) ? (0x7fc00000u | (mant << 13)) : 0x7f800000u;
        return __uint_as_float(sign | payload);
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += QSA_SHFL_XOR(v, off);
    }
    return v;
}

__device__ __forceinline__ float qsa_block_sum(float val, float* smem, unsigned int tid, unsigned int bsz) {
    float w = qsa_warp_sum(val);
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    if (lane == 0u) {
        smem[warp] = w;
    }
    __syncthreads();
    unsigned int nw = (bsz + 31u) >> 5;
    float total = (tid < nw) ? smem[tid] : 0.0f;
    if (warp == 0u) {
        total = qsa_warp_sum(total);
        if (lane == 0u) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ unsigned int qsa_order_key(float s) {
    float v = s + 0.0f;
    if (!(v == v)) {
        return 0u;
    }
    unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Pool up to `b_new_max` newly completed blocks from `(idx_tail ++ k_raw)`,
// apply RMSNorm (`k_gain`) + NeoX partial M-RoPE (`cos_b`, `sin_b`), and write
// to `out[out_pool_elem_off ..]`.
extern "C" __global__ void qwen4_qsa_pool_blocks(
    float* arena,
    unsigned long long idx_tail_byte_off,
    unsigned long long k_raw_byte_off,
    unsigned long long k_gain_byte_off,
    unsigned long long cos_b_byte_off,
    unsigned long long sin_b_byte_off,
    unsigned long long out_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned int s,
    unsigned int r,
    unsigned int hd_idx,
    unsigned int rope_half,
    unsigned int rot_half,
    unsigned int b_new_max,
    unsigned int out_pool_elem_off,
    float eps
) {
    unsigned int b = blockIdx.x;
    if (b >= b_new_max || hd_idx > QSA_MAX_IDX_DIM) {
        return;
    }
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* idx_tail = reinterpret_cast<const float*>(base + idx_tail_byte_off);
    const float* k_raw = reinterpret_cast<const float*>(base + k_raw_byte_off);
    const float* k_gain = reinterpret_cast<const float*>(base + k_gain_byte_off);
    const float* cos_b = reinterpret_cast<const float*>(base + cos_b_byte_off);
    const float* sin_b = reinterpret_cast<const float*>(base + sin_b_byte_off);
    float* out_f32 = reinterpret_cast<float*>(base + out_byte_off) + out_pool_elem_off;
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);

    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > s) {
        real_len = s;
    }
    unsigned int tail_len = (r > 1u) ? (pos_0 % r) : 0u;
    unsigned int tail_start = (r > 1u) ? ((r - 1u) - tail_len) : 0u;
    unsigned int n_complete = (tail_len + real_len) / r;

    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    if (b >= n_complete) {
        if (tid < hd_idx) {
            out_f32[b * hd_idx + tid] = 0.0f;
        }
        return;
    }

    __shared__ float smem[16];
    __shared__ float x_sh[QSA_MAX_IDX_DIM];

    float val = 0.0f;
    if (tid < hd_idx) {
        float acc = 0.0f;
        for (unsigned int j = 0u; j < r; ++j) {
            unsigned int m = b * r + j;
            if (m < tail_len) {
                acc += idx_tail[(tail_start + m) * hd_idx + tid];
            } else {
                acc += k_raw[(m - tail_len) * hd_idx + tid];
            }
        }
        val = acc / (float)r;
    }

    float n_inv = 1.0f / (float)hd_idx;
    float mean = qsa_block_sum(val, smem, tid, bsz) * n_inv;
    float diff = (tid < hd_idx) ? (val - mean) : 0.0f;
    float dev = qsa_block_sum(diff * diff, smem, tid, bsz);
    float inv_rms = rsqrtf(dev * n_inv + mean * mean + eps);

    float xn = 0.0f;
    if (tid < hd_idx) {
        xn = val * inv_rms * k_gain[tid];
        x_sh[tid] = xn;
    }
    __syncthreads();

    if (tid < hd_idx) {
        unsigned int n_rot = rot_half * 2u;
        float res = xn;
        if (tid < rot_half) {
            float c = cos_b[b * rope_half + tid];
            float sn = sin_b[b * rope_half + tid];
            res = xn * c - x_sh[tid + rot_half] * sn;
        } else if (tid < n_rot) {
            unsigned int dl = tid - rot_half;
            float c = cos_b[b * rope_half + dl];
            float sn = sin_b[b * rope_half + dl];
            res = xn * c + x_sh[dl] * sn;
        }
        out_f32[b * hd_idx + tid] = res;
    }
}

// Score every past + newly pooled block for each query `qi in 0..s`:
// `score = (sum_h ReLU(q_idx[qi, h] . key)) / sqrt(hd_idx)`.
// Masked / future / incomplete blocks receive `-1.0e30f`.
extern "C" __global__ void qwen4_qsa_score_blocks(
    float* arena,
    unsigned long long idx_pooled_byte_off,
    unsigned long long out_byte_off,
    unsigned long long q_idx_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long scores_scratch_addr,
    unsigned int s,
    unsigned int r,
    unsigned int nh_idx,
    unsigned int hd_idx,
    unsigned int max_blocks_past,
    unsigned int b_new_max,
    unsigned int out_pool_elem_off
) {
    unsigned int qi = blockIdx.y;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int b = blockIdx.x * QSA_SCORE_WARPS + warp;
    unsigned int total_blocks = max_blocks_past + b_new_max;
    if (qi >= s || b >= total_blocks) {
        return;
    }
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* idx_pooled = reinterpret_cast<const float*>(base + idx_pooled_byte_off);
    const float* new_pooled = reinterpret_cast<const float*>(base + out_byte_off) + out_pool_elem_off;
    const float* q_idx = reinterpret_cast<const float*>(base + q_idx_byte_off);
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);
    float* scores = reinterpret_cast<float*>(scores_scratch_addr);

    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > s) {
        real_len = s;
    }
    if (qi >= real_len) {
        if (lane == 0u) {
            scores[qi * total_blocks + b] = -1.0e30f;
        }
        return;
    }

    unsigned int p_past = pos_0 / r;
    unsigned int p_vis = (pos_0 + qi + 1u) / r;
    const float* key = 0;
    if (b < max_blocks_past) {
        if (b >= p_past || b >= p_vis) {
            if (lane == 0u) {
                scores[qi * total_blocks + b] = -1.0e30f;
            }
            return;
        }
        key = idx_pooled + b * hd_idx;
    } else {
        unsigned int delta = b - max_blocks_past;
        if (p_past + delta >= p_vis) {
            if (lane == 0u) {
                scores[qi * total_blocks + b] = -1.0e30f;
            }
            return;
        }
        key = new_pooled + delta * hd_idx;
    }

    float total = 0.0f;
    for (unsigned int h = 0u; h < nh_idx; ++h) {
        const float* qh = q_idx + (qi * nh_idx + h) * hd_idx;
        float dot = 0.0f;
        for (unsigned int d = lane; d < hd_idx; d += 32u) {
            dot += qh[d] * key[d];
        }
        dot = qsa_warp_sum(dot);
        if (dot > 0.0f) {
            total += dot;
        }
    }
    if (lane == 0u) {
        scores[qi * total_blocks + b] = total * rsqrtf((float)hd_idx);
    }
}

// Per-query radix Top-K selection over block scores + per-query tail cells.
// Writes `[count, cell_0, cell_1, ...]` (`uint32_t`) at `out[qi * sel_stride]`.
extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_select_topk(
    float* arena,
    unsigned long long scores_scratch_addr,
    unsigned long long out_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned int s,
    unsigned int r,
    unsigned int k_sel,
    unsigned int max_blocks_past,
    unsigned int b_new_max,
    unsigned int sel_stride
) {
    unsigned int qi = blockIdx.x;
    if (qi >= s) {
        return;
    }
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* scores_all = reinterpret_cast<const float*>(scores_scratch_addr);
    unsigned int* sel_row = reinterpret_cast<unsigned int*>(base + out_byte_off) + qi * sel_stride;
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);

    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > s) {
        real_len = s;
    }
    unsigned int t = threadIdx.x;
    if (qi >= real_len) {
        if (t == 0u) {
            sel_row[0] = 0u;
        }
        return;
    }

    unsigned int abs_pos = pos_0 + qi;
    unsigned int p_past = pos_0 / r;
    unsigned int p_vis = (abs_pos + 1u) / r;
    unsigned int tail_toks = (abs_pos + 1u) % r;

    if (p_vis <= k_sel) {
        unsigned int n_sel = abs_pos + 1u;
        if (t == 0u) {
            sel_row[0] = n_sel;
        }
        for (unsigned int j = t; j < n_sel; j += QSA_TOPK_T) {
            sel_row[1u + j] = j;
        }
        return;
    }

    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_gt[QSA_TOPK_T];
    __shared__ unsigned int s_eq[QSA_TOPK_T];
    __shared__ unsigned int s_digit;
    __shared__ unsigned int s_above;

    unsigned int total_blocks = max_blocks_past + b_new_max;
    const float* sc = scores_all + qi * total_blocks;
    unsigned int per = (total_blocks + QSA_TOPK_T - 1u) / QSA_TOPK_T;
    unsigned int b0 = t * per;
    unsigned int b1 = b0 + per;
    if (b1 > total_blocks) {
        b1 = total_blocks;
    }

    unsigned int prefix = 0u;
    unsigned int above = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0u;
        __syncthreads();
        unsigned int hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (unsigned int b = b0; b < b1; ++b) {
            float sv = sc[b];
            if (sv <= -0.5e30f) {
                continue;
            }
            unsigned int key = qsa_order_key(sv);
            if ((key & hi_mask) == (prefix & hi_mask)) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (t == 0u) {
            unsigned int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                unsigned int nxt = cum + hist[d];
                if (nxt >= k_sel) {
                    break;
                }
                cum = nxt;
            }
            s_digit = (unsigned int)d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (s_digit << shift);
        above = s_above;
        __syncthreads();
    }

    unsigned int thr = prefix;
    unsigned int gt = 0u;
    unsigned int eq = 0u;
    for (unsigned int b = b0; b < b1; ++b) {
        float sv = sc[b];
        if (sv <= -0.5e30f) {
            continue;
        }
        unsigned int key = qsa_order_key(sv);
        if (key > thr) {
            gt += 1u;
        } else if (key == thr) {
            eq += 1u;
        }
    }
    s_gt[t] = gt;
    s_eq[t] = eq;
    __syncthreads();

    for (unsigned int stride = 1u; stride < QSA_TOPK_T; stride <<= 1) {
        unsigned int ag = 0u;
        unsigned int ae = 0u;
        if (t >= stride) {
            ag = s_gt[t - stride];
            ae = s_eq[t - stride];
        }
        __syncthreads();
        s_gt[t] += ag;
        s_eq[t] += ae;
        __syncthreads();
    }

    unsigned int gt_off = s_gt[t] - gt;
    unsigned int total_gt = s_gt[QSA_TOPK_T - 1u];
    unsigned int eq_off = total_gt + (s_eq[t] - eq);
    unsigned int cur_gt = gt_off;
    unsigned int cur_eq = eq_off;

    for (unsigned int b = b0; b < b1; ++b) {
        float sv = sc[b];
        if (sv <= -0.5e30f) {
            continue;
        }
        unsigned int key = qsa_order_key(sv);
        unsigned int dst_b = 0xffffffffu;
        if (key > thr) {
            dst_b = cur_gt++;
        } else if (key == thr && cur_eq < k_sel) {
            dst_b = cur_eq++;
        }
        if (dst_b < k_sel) {
            unsigned int abs_b = (b < max_blocks_past) ? b : (p_past + (b - max_blocks_past));
            unsigned int c0 = abs_b * r;
            for (unsigned int j = 0u; j < r; ++j) {
                sel_row[1u + dst_b * r + j] = c0 + j;
            }
        }
    }

    unsigned int tail_base = 1u + k_sel * r;
    for (unsigned int j = t; j < tail_toks; j += QSA_TOPK_T) {
        sel_row[tail_base + j] = p_vis * r + j;
    }
    if (t == 0u) {
        sel_row[0] = k_sel * r + tail_toks;
    }
}

// Update right-aligned `idx_tail [(r - 1), hd_idx]` in place from `(old_tail ++ k_raw[..commit])`.
extern "C" __global__ void qwen4_qsa_commit_tail(
    float* arena,
    unsigned long long idx_tail_byte_off,
    unsigned long long qsa_out_byte_off,
    unsigned int k_raw_elem_off,
    unsigned int pos_0,
    unsigned int commit,
    unsigned int r,
    unsigned int hd_idx
) {
    if (r <= 1u) {
        return;
    }
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    float* idx_tail = reinterpret_cast<float*>(base + idx_tail_byte_off);
    const float* k_raw = reinterpret_cast<const float*>(base + qsa_out_byte_off) + k_raw_elem_off;

    unsigned int old_tail_len = pos_0 % r;
    unsigned int new_tail_len = (pos_0 + commit) % r;
    unsigned int slots = r - 1u;
    if (new_tail_len == 0u) {
        return;
    }
    unsigned int new_start = slots - new_tail_len;
    unsigned int old_start = slots - old_tail_len;
    unsigned int from_old = (commit < new_tail_len) ? (new_tail_len - commit) : 0u;

    for (unsigned int d = threadIdx.x; d < hd_idx; d += blockDim.x) {
        if (from_old > 0u) {
            unsigned int old_keep_off = old_tail_len - from_old;
            // `new_start <= old_start + old_keep_off` because `commit >= 1`,
            // so reading low-to-high is strictly non-overlapping in place!
            for (unsigned int j = 0u; j < from_old; ++j) {
                idx_tail[(new_start + j) * hd_idx + d] =
                    idx_tail[(old_start + old_keep_off + j) * hd_idx + d];
            }
        }
        unsigned int from_new = new_tail_len - from_old;
        unsigned int new_src_off = commit - from_new;
        for (unsigned int j = 0u; j < from_new; ++j) {
            idx_tail[(new_start + from_old + j) * hd_idx + d] =
                k_raw[(new_src_off + j) * hd_idx + d];
        }
    }
}

// Quantize `(k_cur, v_cur)` `[s, n_kv, head_dim]` into `stage` `[k_q | v_q | k_scale | v_scale]`.
// Grid: `(n_kv, groups * s, 2)`, Block: `(group_size, 1, 1)` with `group_size <= 64`.
extern "C" __global__ void qwen4_kv_quantize_q8(
    float* arena,
    unsigned long long k_cur_byte_off,
    unsigned long long v_cur_byte_off,
    unsigned long long stage_byte_off,
    unsigned int s,
    unsigned int n_kv,
    unsigned int head_dim,
    unsigned int group_size
) {
    unsigned int h = blockIdx.x;
    unsigned int tg = blockIdx.y;
    unsigned int is_v = blockIdx.z;
    unsigned int groups = head_dim / group_size;
    unsigned int qi = tg / groups;
    unsigned int g = tg - qi * groups;
    unsigned int t = threadIdx.x;
    if (h >= n_kv || qi >= s || t >= group_size) {
        return;
    }

    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* cur = reinterpret_cast<const float*>(
        base + (is_v ? v_cur_byte_off : k_cur_byte_off)
    );
    unsigned int elem_idx = ((qi * n_kv + h) * head_dim) + g * group_size + t;
    float x = cur[elem_idx];

    float a = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = QSA_SHFL_XOR(a, off);
        a = fmaxf(a, other);
    }
    __shared__ float warp_max[2];
    if ((t & 31u) == 0u) {
        warp_max[t >> 5] = a;
    }
    __syncthreads();
    float amax = (group_size > 32u) ? fmaxf(warp_max[0], warp_max[1]) : warp_max[0];
    unsigned short sbits = qsa_f32_to_f16_bits(amax / 127.0f);
    float sf = qsa_f16_bits_to_f32(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = (int)rintf(x / sf);
        if (q < -127) {
            q = -127;
        } else if (q > 127) {
            q = 127;
        }
    }

    unsigned int row_q_bytes = n_kv * head_dim;
    unsigned int row_s_bytes = n_kv * groups * 2u;
    unsigned int q_blk = ((s * row_q_bytes + 15u) / 16u) * 16u;
    unsigned int s_blk = ((s * row_s_bytes + 15u) / 16u) * 16u;
    unsigned char* stage = base + stage_byte_off;

    signed char* q_dst = reinterpret_cast<signed char*>(stage + (is_v ? q_blk : 0u));
    q_dst[elem_idx] = (signed char)q;

    if (t == 0u) {
        unsigned short* s_dst = reinterpret_cast<unsigned short*>(
            stage + 2u * q_blk + (is_v ? s_blk : 0u)
        );
        s_dst[(qi * n_kv + h) * groups + g] = sbits;
    }
}

template <int EPL>
__device__ __forceinline__ void rlx_qwen4_kv_attend_partial(
    unsigned char* base,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    float scale,
    unsigned int row,
    unsigned int lane,
    unsigned int j_begin,
    unsigned int j_end,
    float (&o_acc)[EPL],
    float& m_out,
    float& l_out,
    unsigned int& o_base_out
) {
    unsigned int qi = row % seq_q;
    unsigned int h = row / seq_q;
    unsigned int kv_group = (n_kv > 0u) ? (heads / n_kv) : 1u;
    unsigned int kvh = (kv_group > 1u) ? (h / kv_group) : h;

    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);
    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > seq_q) {
        real_len = seq_q;
    }

    unsigned int o_base = (qi * heads + h) * head_dim;
    o_base_out = o_base;

    if (qi >= real_len) {
        #pragma unroll
        for (int e = 0; e < EPL; ++e) {
            o_acc[e] = 0.0f;
        }
        m_out = -3.4e38f;
        l_out = 0.0f;
        return;
    }

    const unsigned int* sel_row = reinterpret_cast<const unsigned int*>(base + sel_byte_off) + qi * sel_stride;
    unsigned int n_sel = has_qsa ? sel_row[0] : (pos_0 + qi + 1u);

    const float* q_ptr = reinterpret_cast<const float*>(base + q_byte_off) + (qi * heads + h) * head_dim;
    float q_reg[EPL];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        unsigned int d = (unsigned int)e * QSA_LANES + lane;
        q_reg[e] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_acc[e] = 0.0f;
    }

    unsigned int groups = (group_size > 0u) ? (head_dim / group_size) : 1u;
    unsigned int row_q_bytes = n_kv * head_dim;
    unsigned int row_s_bytes = n_kv * groups * 2u;
    unsigned int q_blk = ((seq_q * row_q_bytes + 15u) / 16u) * 16u;
    unsigned int s_blk = ((seq_q * row_s_bytes + 15u) / 16u) * 16u;
    const signed char* kq_past = reinterpret_cast<const signed char*>(base + past_k_byte_off);
    const signed char* vq_past = reinterpret_cast<const signed char*>(base + past_v_byte_off);
    const unsigned short* ks_past = reinterpret_cast<const unsigned short*>(base + k_aux_byte_off);
    const unsigned short* vs_past = reinterpret_cast<const unsigned short*>(base + v_aux_byte_off);
    const signed char* kq_new = reinterpret_cast<const signed char*>(base + stage_byte_off);
    const signed char* vq_new = reinterpret_cast<const signed char*>(base + stage_byte_off + q_blk);
    const unsigned short* ks_new = reinterpret_cast<const unsigned short*>(base + stage_byte_off + 2u * q_blk);
    const unsigned short* vs_new = reinterpret_cast<const unsigned short*>(base + stage_byte_off + 2u * q_blk + s_blk);

    const float* kf_past = reinterpret_cast<const float*>(base + past_k_byte_off);
    const float* vf_past = reinterpret_cast<const float*>(base + past_v_byte_off);
    const float* kf_new = reinterpret_cast<const float*>(base + k_aux_byte_off);
    const float* vf_new = reinterpret_cast<const float*>(base + v_aux_byte_off);

    float m = -3.4e38f;
    float l = 0.0f;
    unsigned int end = (j_end < n_sel) ? j_end : n_sel;

    for (unsigned int j = j_begin; j < end; ++j) {
        unsigned int cell = has_qsa ? sel_row[1u + j] : j;
        bool is_new = (cell >= pos_0);
        unsigned int r_idx = is_new ? (cell - pos_0) : cell;
        unsigned int head_row = r_idx * n_kv + kvh;

        float part = 0.0f;
        if (is_int8) {
            const signed char* kr = (is_new ? kq_new : kq_past) + head_row * head_dim;
            const unsigned short* ksr = (is_new ? ks_new : ks_past) + head_row * groups;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                unsigned int d = (unsigned int)e * QSA_LANES + lane;
                if (d < head_dim) {
                    float ks = qsa_f16_bits_to_f32(ksr[d / group_size]);
                    part += q_reg[e] * ((float)kr[d] * ks);
                }
            }
        } else {
            const float* kr = (is_new ? kf_new : kf_past) + head_row * head_dim;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                unsigned int d = (unsigned int)e * QSA_LANES + lane;
                if (d < head_dim) {
                    part += q_reg[e] * kr[d];
                }
            }
        }

        part = qsa_warp_sum(part);
        float score = part * scale;
        float m_new = fmaxf(m, score);
        float e_old = (m <= -1.0e30f) ? 0.0f : expf(m - m_new);
        float e_cur = expf(score - m_new);
        l = e_old * l + e_cur;

        if (is_int8) {
            const signed char* vr = (is_new ? vq_new : vq_past) + head_row * head_dim;
            const unsigned short* vsr = (is_new ? vs_new : vs_past) + head_row * groups;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                unsigned int d = (unsigned int)e * QSA_LANES + lane;
                float vv = 0.0f;
                if (d < head_dim) {
                    float vs = qsa_f16_bits_to_f32(vsr[d / group_size]);
                    vv = (float)vr[d] * vs;
                }
                o_acc[e] = e_old * o_acc[e] + e_cur * vv;
            }
        } else {
            const float* vr = (is_new ? vf_new : vf_past) + head_row * head_dim;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                unsigned int d = (unsigned int)e * QSA_LANES + lane;
                float vv = (d < head_dim) ? vr[d] : 0.0f;
                o_acc[e] = e_old * o_acc[e] + e_cur * vv;
            }
        }
        m = m_new;
    }

    m_out = m;
    l_out = l;
}

template <int EPL>
__device__ __forceinline__ void rlx_qwen4_kv_attend_row(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    float scale,
    unsigned int row,
    unsigned int lane
) {
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    float o_acc[EPL];
    float m, l;
    unsigned int o_base;
    rlx_qwen4_kv_attend_partial<EPL>(
        base, q_byte_off, past_k_byte_off, past_v_byte_off, k_aux_byte_off,
        v_aux_byte_off, stage_byte_off, sel_byte_off, ctrl_byte_off, out_byte_off,
        heads, n_kv, seq_q, head_dim, group_size, sel_stride, has_qsa, is_int8,
        scale, row, lane, 0u, max_cells, o_acc, m, l, o_base
    );
    float* out_f32 = reinterpret_cast<float*>(base + out_byte_off);
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        unsigned int d = (unsigned int)e * QSA_LANES + lane;
        if (d < head_dim) {
            out_f32[o_base + d] = o_acc[e] * inv_l;
        }
    }
}

template <int EPL>
__device__ __forceinline__ void rlx_qwen4_kv_attend_split_row(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    float scale,
    unsigned int row,
    unsigned int group,
    unsigned int lane,
    unsigned int groups,
    float* smem
) {
    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);
    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > seq_q) {
        real_len = seq_q;
    }
    unsigned int qi = row % seq_q;
    const unsigned int* sel_row = reinterpret_cast<const unsigned int*>(base + sel_byte_off) + qi * sel_stride;
    unsigned int n_sel = (qi < real_len) ? (has_qsa ? sel_row[0] : (pos_0 + qi + 1u)) : 0u;
    if (n_sel > max_cells) {
        n_sel = max_cells;
    }
    unsigned int chunk = (n_sel + groups - 1u) / groups;
    unsigned int j_begin = (group * chunk < n_sel) ? (group * chunk) : n_sel;
    unsigned int j_end = (j_begin + chunk < n_sel) ? (j_begin + chunk) : n_sel;

    float o_acc[EPL];
    float m, l;
    unsigned int o_base;
    rlx_qwen4_kv_attend_partial<EPL>(
        base, q_byte_off, past_k_byte_off, past_v_byte_off, k_aux_byte_off,
        v_aux_byte_off, stage_byte_off, sel_byte_off, ctrl_byte_off, out_byte_off,
        heads, n_kv, seq_q, head_dim, group_size, sel_stride, has_qsa, is_int8,
        scale, row, lane, j_begin, j_end, o_acc, m, l, o_base
    );

    unsigned int width = (unsigned int)EPL * QSA_LANES;
    float* s_m = smem;
    float* s_l = smem + groups;
    float* s_o = smem + 2u * groups;
    if (lane == 0u) {
        s_m[group] = m;
        s_l[group] = l;
    }
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        s_o[group * width + (unsigned int)e * QSA_LANES + lane] = o_acc[e];
    }
    __syncthreads();

    float m_all = -3.4e38f;
    for (unsigned int g = 0u; g < groups; ++g) {
        m_all = fmaxf(m_all, s_m[g]);
    }
    float l_all = 0.0f;
    for (unsigned int g = 0u; g < groups; ++g) {
        float w = (s_m[g] <= -1.0e30f) ? 0.0f : expf(s_m[g] - m_all);
        l_all += w * s_l[g];
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float* out_f32 = reinterpret_cast<float*>(base + out_byte_off);
    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int g = 0u; g < groups; ++g) {
            float w = (s_m[g] <= -1.0e30f) ? 0.0f : expf(s_m[g] - m_all);
            acc += w * s_o[g * width + d];
        }
        out_f32[o_base + d] = acc * inv_l;
    }
}

extern "C" __global__ void qwen4_kv_attend_q8_warp(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    unsigned int scale_bits
) {
    if (head_dim > QSA_MAX_HEAD_DIM) {
        return;
    }
    float scale = __int_as_float((int)scale_bits);
    unsigned int group = threadIdx.x / QSA_LANES;
    unsigned int lane = threadIdx.x % QSA_LANES;
    unsigned int groups_per_block = blockDim.x / QSA_LANES;
    unsigned int row = blockIdx.x * groups_per_block + group;
    if (row >= heads * seq_q) {
        return;
    }

#define QSA_KV_ROW_CALL(EPL_)                                                   \
    rlx_qwen4_kv_attend_row<EPL_>(                                              \
        arena, q_byte_off, past_k_byte_off, past_v_byte_off, k_aux_byte_off,    \
        v_aux_byte_off, stage_byte_off, sel_byte_off, ctrl_byte_off,            \
        out_byte_off, heads, n_kv, seq_q, head_dim, group_size, sel_stride,     \
        has_qsa, is_int8, max_cells, scale, row, lane)

    if (head_dim <= 32u)       { QSA_KV_ROW_CALL(1); }
    else if (head_dim <= 64u)  { QSA_KV_ROW_CALL(2); }
    else if (head_dim <= 128u) { QSA_KV_ROW_CALL(4); }
    else if (head_dim <= 256u) { QSA_KV_ROW_CALL(8); }
    else                       { QSA_KV_ROW_CALL(16); }

#undef QSA_KV_ROW_CALL
}

// Companion tail/unaligned kernel for `qwen4_kv_attend_q8_wmma_quad_f16`:
// skips rows `(pos_0 & 3u) == 0u && qi < (real_len & ~3u)` already covered
// by the quad WMMA grid while keeping dynamic `pos_0`/`real_len` hipGraph-safe.
extern "C" __global__ void qwen4_kv_attend_q8_warp_tail(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    unsigned int scale_bits
) {
    if (head_dim > QSA_MAX_HEAD_DIM) {
        return;
    }
    unsigned int group = threadIdx.x / QSA_LANES;
    unsigned int lane = threadIdx.x % QSA_LANES;
    unsigned int groups_per_block = blockDim.x / QSA_LANES;
    unsigned int row = blockIdx.x * groups_per_block + group;
    if (row >= heads * seq_q) {
        return;
    }
    const unsigned char* base = reinterpret_cast<const unsigned char*>(arena);
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);
    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > seq_q) {
        real_len = seq_q;
    }
    unsigned int qi = row % seq_q;
    if ((pos_0 & 3u) == 0u && qi < (real_len & ~3u)) {
        return;
    }
    float scale = __int_as_float((int)scale_bits);

#define QSA_KV_ROW_TAIL_CALL(EPL_)                                              \
    rlx_qwen4_kv_attend_row<EPL_>(                                              \
        arena, q_byte_off, past_k_byte_off, past_v_byte_off, k_aux_byte_off,    \
        v_aux_byte_off, stage_byte_off, sel_byte_off, ctrl_byte_off,            \
        out_byte_off, heads, n_kv, seq_q, head_dim, group_size, sel_stride,     \
        has_qsa, is_int8, max_cells, scale, row, lane)

    if (head_dim <= 32u)       { QSA_KV_ROW_TAIL_CALL(1); }
    else if (head_dim <= 64u)  { QSA_KV_ROW_TAIL_CALL(2); }
    else if (head_dim <= 128u) { QSA_KV_ROW_TAIL_CALL(4); }
    else if (head_dim <= 256u) { QSA_KV_ROW_TAIL_CALL(8); }
    else                       { QSA_KV_ROW_TAIL_CALL(16); }

#undef QSA_KV_ROW_TAIL_CALL
}

extern "C" __global__ void __launch_bounds__(512) qwen4_kv_attend_q8_split(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    unsigned int scale_bits
) {
    extern __shared__ float qsa_attn_split_smem[];
    if (head_dim > QSA_MAX_HEAD_DIM) {
        return;
    }
    float scale = __int_as_float((int)scale_bits);
    unsigned int row = blockIdx.x;
    if (row >= heads * seq_q) {
        return;
    }
    unsigned int group = threadIdx.x / QSA_LANES;
    unsigned int lane = threadIdx.x % QSA_LANES;
    unsigned int groups = blockDim.x / QSA_LANES;

#define QSA_KV_SPLIT_CALL(EPL_)                                                 \
    rlx_qwen4_kv_attend_split_row<EPL_>(                                        \
        arena, q_byte_off, past_k_byte_off, past_v_byte_off, k_aux_byte_off,    \
        v_aux_byte_off, stage_byte_off, sel_byte_off, ctrl_byte_off,            \
        out_byte_off, heads, n_kv, seq_q, head_dim, group_size, sel_stride,     \
        has_qsa, is_int8, max_cells, scale, row, group, lane, groups,           \
        qsa_attn_split_smem)

    if (head_dim <= 32u)       { QSA_KV_SPLIT_CALL(1); }
    else if (head_dim <= 64u)  { QSA_KV_SPLIT_CALL(2); }
    else if (head_dim <= 128u) { QSA_KV_SPLIT_CALL(4); }
    else if (head_dim <= 256u) { QSA_KV_SPLIT_CALL(8); }
    else                       { QSA_KV_SPLIT_CALL(16); }

#undef QSA_KV_SPLIT_CALL
}

// ---------------------------------------------------------------------------
// Ciru-CROWN B_q=4 Exact-Masked Full-Union QSA WMMA Prefill Kernel
// Modeled on `qsa_wmma_packed.loom` (`@qsa_wmma_packed_prefill`):
//   - 256 threads = 2 wave-groups x 4 Wave32 sub-waves (`wg_sub in 0..1`, `sw in 0..3`)
//   - 22,784 B LDS exact overlay:
//       Merge Path: s0..s3[512] (0..8192) -> m01/m23 (8192..18432) -> warp_scan (18432..18464)
//                   -> umsk[2048] (18688..20736) + tsrc[2048] (20736..22784)
//       Attention:  wg0/wg1 scratch (0..10496) + pblk_lds[2048] (10496..18688) + umsk (18688..20736)
//   - Q-after-merge, zero-i1 bitwise V-mask, V-hoisted 16x16x16 WMMA with INT8 KV dequant.
// ---------------------------------------------------------------------------

#if defined(__HIP_DEVICE_COMPILE__)
typedef _Float16 qsa_wmma_half8 __attribute__((ext_vector_type(8)));
typedef _Float16 qsa_wmma_half16 __attribute__((ext_vector_type(16)));
typedef float qsa_wmma_float8 __attribute__((ext_vector_type(8)));
#endif

__device__ __forceinline__ void qsa_quad_bitonic_sort512(int* arr, unsigned int tid) {
    // 256 threads sort 512 int32 block IDs in-place in LDS.
    for (unsigned int k = 2u; k <= 512u; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            unsigned int ixj = (tid & ~(j - 1u)) * 2u + (tid & (j - 1u));
            unsigned int partner = ixj + j;
            if (partner < 512u) {
                int a = arr[ixj];
                int b = arr[partner];
                bool desc = ((ixj & k) != 0u);
                if ((a > b) ^ desc) {
                    arr[ixj] = b;
                    arr[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void qsa_mp_512_256(
    const int* __restrict__ a,
    const int* __restrict__ b,
    unsigned char tag_a,
    unsigned char tag_b,
    int* __restrict__ out_blk,
    unsigned char* __restrict__ out_src,
    unsigned int tid
) {
    unsigned int diag = tid * 4u;
    unsigned int lo = (diag > 512u) ? (diag - 512u) : 0u;
    unsigned int hi = (diag < 512u) ? diag : 512u;
    #pragma unroll
    for (int it = 0; it < 10; ++it) {
        if (lo < hi) {
            unsigned int mid = (lo + hi) >> 1u;
            unsigned int bm1 = diag - mid - 1u;
            if (a[mid] <= b[bm1]) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
    }
    unsigned int ai = lo;
    unsigned int bi = diag - ai;
    #pragma unroll
    for (unsigned int j = 0u; j < 4u; ++j) {
        bool a_in = (ai < 512u);
        bool b_in = (bi < 512u);
        int va = a_in ? a[ai] : 0x7fffffff;
        int vb = b_in ? b[bi] : 0x7fffffff;
        bool pa = a_in && (!b_in || va <= vb);
        out_blk[diag + j] = pa ? va : vb;
        out_src[diag + j] = pa ? tag_a : tag_b;
        if (pa) { ai += 1u; } else { bi += 1u; }
    }
}

__device__ __forceinline__ unsigned int qsa_mp_1024_dedup4(
    const int* __restrict__ a_blk,
    const unsigned char* __restrict__ a_src,
    const int* __restrict__ b_blk,
    const unsigned char* __restrict__ b_src,
    int* __restrict__ t_blk,
    unsigned char* __restrict__ t_src,
    int* __restrict__ u_lblk,
    unsigned char* __restrict__ u_mask,
    int* __restrict__ warp_scan,
    unsigned int tid
) {
    unsigned int diag = tid * 8u;
    unsigned int lo = (diag > 1024u) ? (diag - 1024u) : 0u;
    unsigned int hi = (diag < 1024u) ? diag : 1024u;
    #pragma unroll
    for (int it = 0; it < 11; ++it) {
        if (lo < hi) {
            unsigned int mid = (lo + hi) >> 1u;
            unsigned int bm1 = diag - mid - 1u;
            if (a_blk[mid] <= b_blk[bm1]) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
    }
    unsigned int ai = lo;
    unsigned int bi = diag - ai;
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        bool a_in = (ai < 1024u);
        bool b_in = (bi < 1024u);
        int va = a_in ? a_blk[ai] : 0x7fffffff;
        int vb = b_in ? b_blk[bi] : 0x7fffffff;
        unsigned char sa = a_in ? a_src[ai] : 0u;
        unsigned char sb = b_in ? b_src[bi] : 0u;
        bool pa = a_in && (!b_in || va <= vb);
        t_blk[diag + j] = pa ? va : vb;
        t_src[diag + j] = pa ? sa : sb;
        if (pa) { ai += 1u; } else { bi += 1u; }
    }
    __syncthreads();

    int my_cnt = 0;
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        unsigned int k = diag + j;
        int vk = t_blk[k];
        if (vk != 0x7fffffff && (k == 0u || vk != t_blk[k - 1u])) {
            my_cnt += 1;
        }
    }

    // 256-thread workgroup exclusive scan over `my_cnt` (8 Wave32 warps).
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    int val = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int other = QSA_SHFL_UP(val, off);
        if ((int)lane >= off) {
            val += other;
        }
    }
    if (lane == 31u) {
        warp_scan[warp] = val;
    }
    __syncthreads();
    if (warp == 0u) {
        int wt = (lane < 8u) ? warp_scan[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int other = QSA_SHFL_UP(wt, off);
            if ((int)lane >= off) {
                wt += other;
            }
        }
        if (lane < 8u) {
            warp_scan[lane] = wt;
        }
    }
    __syncthreads();

    int warp_excl = (warp > 0u) ? warp_scan[warp - 1u] : 0;
    int total_u = warp_scan[7];
    int pos = warp_excl + (val - my_cnt);

    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        unsigned int k = diag + j;
        int vk = t_blk[k];
        if (vk != 0x7fffffff && (k == 0u || vk != t_blk[k - 1u])) {
            unsigned char m = t_src[k];
            #pragma unroll
            for (unsigned int d = 1u; d < 4u; ++d) {
                unsigned int kd = k + d;
                if (kd < 2048u && t_blk[kd] == vk) {
                    m |= t_src[kd];
                }
            }
            u_lblk[pos] = vk;
            u_mask[pos] = m;
            pos += 1;
        }
    }
    __syncthreads();
    return (unsigned int)total_u;
}

#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ void qsa_wp_softmax_blk4_f16(
    qsa_wmma_float8 sc,
    unsigned int hit4,
    float scale,
    float& cm,
    float& cl,
    float& al_out,
    qsa_wmma_half16& p16_out
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    // On gfx12 w32 WMMA, parity=0 (lane < 16) holds M=0..7 (blocks 0,1)
    // and parity=1 (lane >= 16) holds M=8..15 (blocks 2,3).
    unsigned int parity = (threadIdx.x & 31u) >> 4u;
    unsigned int ok0 = ((hit4 >> (parity * 16u)) & 0x00FFu) != 0u;
    unsigned int ok1 = ((hit4 >> (parity * 16u + 8u)) & 0x00FFu) != 0u;

    float s0 = ok0 ? sc[0] : -1.0e30f;
    float s1 = ok0 ? sc[1] : -1.0e30f;
    float s2 = ok0 ? sc[2] : -1.0e30f;
    float s3 = ok0 ? sc[3] : -1.0e30f;
    float s4 = ok1 ? sc[4] : -1.0e30f;
    float s5 = ok1 ? sc[5] : -1.0e30f;
    float s6 = ok1 ? sc[6] : -1.0e30f;
    float s7 = ok1 ? sc[7] : -1.0e30f;

    float m01 = fmaxf(s0, s1);
    float m23 = fmaxf(s2, s3);
    float m45 = fmaxf(s4, s5);
    float m67 = fmaxf(s6, s7);
    float m_loc = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
    float m_peer = QSA_SHFL_XOR(m_loc, 16);
    float nm = fmaxf(cm, fmaxf(m_loc, m_peer));

    float p0 = ok0 ? expf((s0 - nm) * scale) : 0.0f;
    float p1 = ok0 ? expf((s1 - nm) * scale) : 0.0f;
    float p2 = ok0 ? expf((s2 - nm) * scale) : 0.0f;
    float p3 = ok0 ? expf((s3 - nm) * scale) : 0.0f;
    float p4 = ok1 ? expf((s4 - nm) * scale) : 0.0f;
    float p5 = ok1 ? expf((s5 - nm) * scale) : 0.0f;
    float p6 = ok1 ? expf((s6 - nm) * scale) : 0.0f;
    float p7 = ok1 ? expf((s7 - nm) * scale) : 0.0f;

    float s_loc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    float s_peer = QSA_SHFL_XOR(s_loc, 16);
    float s_blk = s_loc + s_peer;
    float al = (cl > 0.0f) ? expf((cm - nm) * scale) : 0.0f;
    cl = cl * al + s_blk;
    cm = nm;
    al_out = al;

    // On gfx12, p0..p7 of parity=0 are M=0..7 and p0..p7 of parity=1 are M=8..15;
    // pack directly into p16_out[0..7] for the current half without LDS exchange.
    p16_out[0] = (_Float16)p0;
    p16_out[1] = (_Float16)p1;
    p16_out[2] = (_Float16)p2;
    p16_out[3] = (_Float16)p3;
    p16_out[4] = (_Float16)p4;
    p16_out[5] = (_Float16)p5;
    p16_out[6] = (_Float16)p6;
    p16_out[7] = (_Float16)p7;
    #pragma unroll
    for (int t = 8; t < 16; ++t) {
        p16_out[t] = (_Float16)0.0f;
    }
#else
    unsigned int ok0 = (hit4 & 0x000000FFu) != 0u;
    unsigned int ok1 = (hit4 & 0x0000FF00u) != 0u;
    unsigned int ok2 = (hit4 & 0x00FF0000u) != 0u;
    unsigned int ok3 = (hit4 & 0xFF000000u) != 0u;

    float s0 = ok0 ? sc[0] : -1.0e30f;
    float s1 = ok0 ? sc[1] : -1.0e30f;
    float s2 = ok1 ? sc[2] : -1.0e30f;
    float s3 = ok1 ? sc[3] : -1.0e30f;
    float s4 = ok2 ? sc[4] : -1.0e30f;
    float s5 = ok2 ? sc[5] : -1.0e30f;
    float s6 = ok3 ? sc[6] : -1.0e30f;
    float s7 = ok3 ? sc[7] : -1.0e30f;

    float m01 = fmaxf(s0, s1);
    float m23 = fmaxf(s2, s3);
    float m45 = fmaxf(s4, s5);
    float m67 = fmaxf(s6, s7);
    float m_loc = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
    float m_peer = QSA_SHFL_XOR(m_loc, 16);
    float nm = fmaxf(cm, fmaxf(m_loc, m_peer));

    float p0 = ok0 ? expf((s0 - nm) * scale) : 0.0f;
    float p1 = ok0 ? expf((s1 - nm) * scale) : 0.0f;
    float p2 = ok1 ? expf((s2 - nm) * scale) : 0.0f;
    float p3 = ok1 ? expf((s3 - nm) * scale) : 0.0f;
    float p4 = ok2 ? expf((s4 - nm) * scale) : 0.0f;
    float p5 = ok2 ? expf((s5 - nm) * scale) : 0.0f;
    float p6 = ok3 ? expf((s6 - nm) * scale) : 0.0f;
    float p7 = ok3 ? expf((s7 - nm) * scale) : 0.0f;

    float s_loc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    float s_peer = QSA_SHFL_XOR(s_loc, 16);
    float s_blk = s_loc + s_peer;
    float al = (cl > 0.0f) ? expf((cm - nm) * scale) : 0.0f;
    cl = cl * al + s_blk;
    cm = nm;
    al_out = al;

    // Pack 8 local f16 probabilities interleaved with XOR-16 peer into 16xf16 (8 uint32 words).
    auto pack2 = [](_Float16 a, _Float16 b) -> unsigned int {
        union { _Float16 h[2]; unsigned int u; } x;
        x.h[0] = a; x.h[1] = b;
        return x.u;
    };
    unsigned int w0 = ok0 ? pack2((_Float16)p0, (_Float16)p1) : 0u;
    unsigned int w1 = ok1 ? pack2((_Float16)p2, (_Float16)p3) : 0u;
    unsigned int w2 = ok2 ? pack2((_Float16)p4, (_Float16)p5) : 0u;
    unsigned int w3 = ok3 ? pack2((_Float16)p6, (_Float16)p7) : 0u;
    unsigned int o0 = (unsigned int)QSA_SHFL_XOR((int)w0, 16);
    unsigned int o1 = (unsigned int)QSA_SHFL_XOR((int)w1, 16);
    unsigned int o2 = (unsigned int)QSA_SHFL_XOR((int)w2, 16);
    unsigned int o3 = (unsigned int)QSA_SHFL_XOR((int)w3, 16);

    union {
        qsa_wmma_half16 h;
        unsigned int u[8];
    } box;
    box.u[0] = (w0 & 0xFFFFu) | ((o0 & 0xFFFFu) << 16u);
    box.u[1] = (w0 >> 16u) | (o0 & 0xFFFF0000u);
    box.u[2] = (w1 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16u);
    box.u[3] = (w1 >> 16u) | (o1 & 0xFFFF0000u);
    box.u[4] = (w2 & 0xFFFFu) | ((o2 & 0xFFFFu) << 16u);
    box.u[5] = (w2 >> 16u) | (o2 & 0xFFFF0000u);
    box.u[6] = (w3 & 0xFFFFu) | ((o3 & 0xFFFFu) << 16u);
    box.u[7] = (w3 >> 16u) | (o3 & 0xFFFF0000u);
    p16_out = box.h;
#endif
}

__device__ __forceinline__ _Float16 qsa_quad_read_kv_elem(
    const signed char* __restrict__ q_past,
    const unsigned short* __restrict__ s_past,
    const signed char* __restrict__ q_new,
    const unsigned short* __restrict__ s_new,
    unsigned int cell,
    unsigned int pos_0,
    unsigned int n_kv,
    unsigned int kvh,
    unsigned int head_dim,
    unsigned int groups,
    unsigned int group_size,
    unsigned int d
) {
    bool is_new = (cell >= pos_0);
    unsigned int r_idx = is_new ? (cell - pos_0) : cell;
    unsigned int head_row = r_idx * n_kv + kvh;
    signed char qv = (is_new ? q_new : q_past)[head_row * head_dim + d];
    unsigned short sbits = (is_new ? s_new : s_past)[head_row * groups + (d / group_size)];
    union {
        unsigned short u;
        _Float16 h;
    } su;
    su.u = sbits;
    return (_Float16)((float)qv * (float)su.h);
}
#endif // __HIP_DEVICE_COMPILE__

// Exact-masked full-union B_q=4 QSA prefill kernel (`<= 2,048` deduplicated blocks).
// Grid: `(seq_q / 4, n_kv, 1)`, Block: `(256, 1, 1)` (8 Wave32 waves, 22,784 B LDS).
extern "C" __global__ void __launch_bounds__(256, 1) qwen4_kv_attend_q8_wmma_quad_f16(
    float* arena,
    unsigned long long q_byte_off,
    unsigned long long past_k_byte_off,
    unsigned long long past_v_byte_off,
    unsigned long long k_aux_byte_off,
    unsigned long long v_aux_byte_off,
    unsigned long long stage_byte_off,
    unsigned long long sel_byte_off,
    unsigned long long ctrl_byte_off,
    unsigned long long out_byte_off,
    unsigned int heads,
    unsigned int n_kv,
    unsigned int seq_q,
    unsigned int head_dim,
    unsigned int group_size,
    unsigned int sel_stride,
    unsigned int k_sel,
    unsigned int has_qsa,
    unsigned int is_int8,
    unsigned int max_cells,
    unsigned int scale_bits
) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    __shared__ __attribute__((aligned(16))) unsigned char qsa_quad_lds[22784];

    if (head_dim > 256u || n_kv == 0u || (heads % n_kv) != 0u || k_sel > 512u || is_int8 == 0u) {
        return;
    }
    unsigned int q_per_kv = heads / n_kv;
    if (q_per_kv > 8u) {
        return;
    }

    unsigned char* base = reinterpret_cast<unsigned char*>(arena);
    const float* ctrl = reinterpret_cast<const float*>(base + ctrl_byte_off);
    unsigned int pos_0 = (unsigned int)(ctrl[0] + 0.5f);
    unsigned int real_len = (unsigned int)(ctrl[1] + 0.5f);
    if (real_len > seq_q) {
        real_len = seq_q;
    }

    unsigned int tok0 = blockIdx.x * 4u;
    unsigned int kvh = blockIdx.y;
    if ((pos_0 & 3u) != 0u || tok0 + 3u >= real_len || kvh >= n_kv) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int wave = tid >> 5u;
    unsigned int lane = tid & 31u;
    float scale = __int_as_float((int)scale_bits);

    // LDS Merge Path partition (22,784 B total).
    int* s0_lds = reinterpret_cast<int*>(qsa_quad_lds + 0u);
    int* s1_lds = reinterpret_cast<int*>(qsa_quad_lds + 2048u);
    int* s2_lds = reinterpret_cast<int*>(qsa_quad_lds + 4096u);
    int* s3_lds = reinterpret_cast<int*>(qsa_quad_lds + 6144u);
    int* m01_blk = reinterpret_cast<int*>(qsa_quad_lds + 8192u);
    unsigned char* m01_src = qsa_quad_lds + 12288u;
    int* m23_blk = reinterpret_cast<int*>(qsa_quad_lds + 13312u);
    unsigned char* m23_src = qsa_quad_lds + 17408u;
    int* warp_scan_lds = reinterpret_cast<int*>(qsa_quad_lds + 18432u);
    unsigned char* umsk_lds = qsa_quad_lds + 18688u;
    unsigned int* umsk_i32 = reinterpret_cast<unsigned int*>(qsa_quad_lds + 18688u);
    unsigned char* tsrc_lds = qsa_quad_lds + 20736u;
    int* tblk_lds = reinterpret_cast<int*>(qsa_quad_lds + 0u);
    int* pblk_lds = reinterpret_cast<int*>(qsa_quad_lds + 10496u);

    const unsigned int* sel_all = reinterpret_cast<const unsigned int*>(base + sel_byte_off);
    unsigned int n_sel0 = has_qsa ? sel_all[tok0 * sel_stride] : (pos_0 + tok0 + 1u);
    unsigned int n_blk_load = k_sel;
    if (!has_qsa) {
        n_blk_load = (n_sel0 / 4u);
        if (n_blk_load > 512u) n_blk_load = 512u;
    }

    unsigned int comp0_init = (pos_0 + tok0) >> 2u;
    for (unsigned int j = tid; j < 512u; j += 256u) {
        auto rd_blk = [&](unsigned int qt) -> int {
            const unsigned int* row = sel_all + (tok0 + qt) * sel_stride;
            if (has_qsa) {
                if (j < k_sel && (1u + j * 4u) < row[0] + 1u) {
                    unsigned int b_id = row[1u + j * 4u] >> 2u;
                    unsigned int limit_b = (qt == 3u) ? (comp0_init + 1u) : comp0_init;
                    return (b_id < limit_b) ? (int)b_id : 0x7fffffff;
                }
                return 0x7fffffff;
            } else {
                unsigned int vis_b = (pos_0 + tok0 + qt) >> 2u;
                return (j < vis_b) ? (int)j : 0x7fffffff;
            }
        };
        s0_lds[j] = rd_blk(0u);
        s1_lds[j] = rd_blk(1u);
        s2_lds[j] = rd_blk(2u);
        s3_lds[j] = rd_blk(3u);
    }
    __syncthreads();

    if (has_qsa) {
        qsa_quad_bitonic_sort512(s0_lds, tid);
        qsa_quad_bitonic_sort512(s1_lds, tid);
        qsa_quad_bitonic_sort512(s2_lds, tid);
        qsa_quad_bitonic_sort512(s3_lds, tid);
    }

    qsa_mp_512_256(s0_lds, s1_lds, 1u, 2u, m01_blk, m01_src, tid);
    qsa_mp_512_256(s2_lds, s3_lds, 4u, 8u, m23_blk, m23_src, tid);
    __syncthreads();

    unsigned int u_len = qsa_mp_1024_dedup4(
        m01_blk, m01_src, m23_blk, m23_src,
        tblk_lds, tsrc_lds, pblk_lds, umsk_lds, warp_scan_lds, tid
    );
    if (u_len > 2048u) {
        u_len = 2048u;
    }
    unsigned int u_rem = u_len & 3u;
    if (u_rem != 0u && tid < (4u - u_rem)) {
        unsigned int pi = u_len + tid;
        if (pi < 2048u) {
            pblk_lds[pi] = 0;
            umsk_lds[pi] = 0u;
        }
    }
    __syncthreads();

    // Attention LDS overlay (wg_sub in 0..1, sw in 0..3).
    unsigned int wg_sub = wave >> 2u;
    unsigned int sw = wave & 3u;
    unsigned int wg_base = wg_sub * 5248u;
    float* sc_v = reinterpret_cast<float*>(qsa_quad_lds + wg_base);
    float* st_v = reinterpret_cast<float*>(qsa_quad_lds + wg_base + sw * 1024u);
    _Float16* hi_v = reinterpret_cast<_Float16*>(qsa_quad_lds + wg_base + 4096u);
    float* al_view = reinterpret_cast<float*>(qsa_quad_lds + wg_base + 5120u);

    unsigned int r = lane & 15u;
    unsigned int parity = lane >> 4u;
    unsigned int slot_in_chunk = r >> 2u;
    unsigned int mem_in_chunk = r & 3u;
    unsigned int my_q_in_4 = wg_sub * 2u + ((r >= 8u) ? 1u : 0u);
    unsigned int local_h = r & 7u;
    unsigned int q_head = kvh * q_per_kv + local_h;
    unsigned int my_tok = tok0 + my_q_in_4;
    bool q_valid = (local_h < q_per_kv) && (my_tok < real_len);

    // Q-After-Merge: load Q into WMMA fragments after Merge Path so merge regs do not overlap!
    const float* q_ptr = reinterpret_cast<const float*>(base + q_byte_off)
                       + (my_tok * heads + (q_valid ? q_head : 0u)) * head_dim;
#if defined(__gfx1200__) || defined(__gfx1201__)
    qsa_wmma_half8 q0, q1, q2, q3;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        unsigned int k_off = parity * 8u + (unsigned int)t;
        unsigned int d0 = (sw * 4u + 0u) * 16u + k_off;
        unsigned int d1 = (sw * 4u + 1u) * 16u + k_off;
        unsigned int d2 = (sw * 4u + 2u) * 16u + k_off;
        unsigned int d3 = (sw * 4u + 3u) * 16u + k_off;
        q0[t] = (q_valid && d0 < head_dim) ? (_Float16)q_ptr[d0] : (_Float16)0.0f;
        q1[t] = (q_valid && d1 < head_dim) ? (_Float16)q_ptr[d1] : (_Float16)0.0f;
        q2[t] = (q_valid && d2 < head_dim) ? (_Float16)q_ptr[d2] : (_Float16)0.0f;
        q3[t] = (q_valid && d3 < head_dim) ? (_Float16)q_ptr[d3] : (_Float16)0.0f;
    }
#else
    qsa_wmma_half16 q0, q1, q2, q3;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        unsigned int d0 = (sw * 4u + 0u) * 16u + (unsigned int)t;
        unsigned int d1 = (sw * 4u + 1u) * 16u + (unsigned int)t;
        unsigned int d2 = (sw * 4u + 2u) * 16u + (unsigned int)t;
        unsigned int d3 = (sw * 4u + 3u) * 16u + (unsigned int)t;
        q0[t] = (q_valid && d0 < head_dim) ? (_Float16)q_ptr[d0] : (_Float16)0.0f;
        q1[t] = (q_valid && d1 < head_dim) ? (_Float16)q_ptr[d1] : (_Float16)0.0f;
        q2[t] = (q_valid && d2 < head_dim) ? (_Float16)q_ptr[d2] : (_Float16)0.0f;
        q3[t] = (q_valid && d3 < head_dim) ? (_Float16)q_ptr[d3] : (_Float16)0.0f;
    }
#endif

    unsigned int groups = (group_size > 0u) ? (head_dim / group_size) : 1u;
    unsigned int row_q_bytes = n_kv * head_dim;
    unsigned int row_s_bytes = n_kv * groups * 2u;
    unsigned int q_blk = ((seq_q * row_q_bytes + 15u) / 16u) * 16u;
    unsigned int s_blk = ((seq_q * row_s_bytes + 15u) / 16u) * 16u;
    const signed char* kq_past = reinterpret_cast<const signed char*>(base + past_k_byte_off);
    const signed char* vq_past = reinterpret_cast<const signed char*>(base + past_v_byte_off);
    const unsigned short* ks_past = reinterpret_cast<const unsigned short*>(base + k_aux_byte_off);
    const unsigned short* vs_past = reinterpret_cast<const unsigned short*>(base + v_aux_byte_off);
    const signed char* kq_new = reinterpret_cast<const signed char*>(base + stage_byte_off);
    const signed char* vq_new = reinterpret_cast<const signed char*>(base + stage_byte_off + q_blk);
    const unsigned short* ks_new = reinterpret_cast<const unsigned short*>(base + stage_byte_off + 2u * q_blk);
    const unsigned short* vs_new = reinterpret_cast<const unsigned short*>(base + stage_byte_off + 2u * q_blk + s_blk);

    float cm = -1.0e30f;
    float cl = 0.0f;
    qsa_wmma_float8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
    qsa_wmma_float8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};
    qsa_wmma_float8 a2 = {0, 0, 0, 0, 0, 0, 0, 0};
    qsa_wmma_float8 a3 = {0, 0, 0, 0, 0, 0, 0, 0};

    unsigned int my_bit4 = (1u << my_q_in_4) * 0x01010101u;
    unsigned int u_end = ((u_len + 3u) >> 2u) << 2u;
    if (u_end > 2048u) u_end = 2048u;

    for (unsigned int chunk = 0u; chunk < u_end; chunk += 4u) {
        int b0 = pblk_lds[chunk + 0u];
        int b1 = pblk_lds[chunk + 1u];
        int b2 = pblk_lds[chunk + 2u];
        int b3 = pblk_lds[chunk + 3u];
        int my_b = (slot_in_chunk < 2u)
                 ? ((slot_in_chunk == 0u) ? b0 : b1)
                 : ((slot_in_chunk == 2u) ? b2 : b3);
        unsigned int k_cell = (unsigned int)my_b * 4u + mem_in_chunk;
        if (k_cell >= max_cells) k_cell = 0u;

        unsigned int mk_word = umsk_i32[chunk >> 2u];
        unsigned int hit4 = mk_word & my_bit4;
        unsigned int mask4 = ((hit4 & 0x000000FFu) ? 1u : 0u)
                           | ((hit4 & 0x0000FF00u) ? 2u : 0u)
                           | ((hit4 & 0x00FF0000u) ? 4u : 0u)
                           | ((hit4 & 0xFF000000u) ? 8u : 0u);

        qsa_wmma_float8 sc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 k0, k1, k2, k3;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned int k_off = parity * 8u + (unsigned int)t;
            unsigned int d0 = (sw * 4u + 0u) * 16u + k_off;
            unsigned int d1 = (sw * 4u + 1u) * 16u + k_off;
            unsigned int d2 = (sw * 4u + 2u) * 16u + k_off;
            unsigned int d3 = (sw * 4u + 3u) * 16u + k_off;
            k0[t] = (d0 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            k1[t] = (d1 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            k2[t] = (d2 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            k3[t] = (d3 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
        }
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k0, q0, sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k1, q1, sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k2, q2, sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k3, q3, sc);
#else
        {
            qsa_wmma_half16 kt;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 0u) * 16u + (unsigned int)t;
                kt[t] = (d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt, q0, sc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 1u) * 16u + (unsigned int)t;
                kt[t] = (d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt, q1, sc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 2u) * 16u + (unsigned int)t;
                kt[t] = (d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt, q2, sc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 3u) * 16u + (unsigned int)t;
                kt[t] = (d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, k_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt, q3, sc);
        }
#endif
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            sc_v[(sw * 32u + lane) * 8u + (unsigned int)e] = sc[e];
        }
        __syncthreads();

        // V-Hoisting: hoist INT8 V loads + dequant + zero-i1 bitwise V-mask BEFORE softmax!
#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 v0, v1, v2, v3;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned int kv_tok = parity * 8u + (unsigned int)t;
            unsigned int blk_in_4 = kv_tok >> 2u;
            int vb = (blk_in_4 < 2u) ? ((blk_in_4 == 0u) ? b0 : b1) : ((blk_in_4 == 2u) ? b2 : b3);
            unsigned int vc = (unsigned int)vb * 4u + (kv_tok & 3u);
            bool v_ok = ((chunk + blk_in_4) < u_len) && (vc < max_cells);
            unsigned int d0 = (sw * 4u + 0u) * 16u + r;
            unsigned int d1 = (sw * 4u + 1u) * 16u + r;
            unsigned int d2 = (sw * 4u + 2u) * 16u + r;
            unsigned int d3 = (sw * 4u + 3u) * 16u + r;
            v0[t] = (v_ok && d0 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            v1[t] = (v_ok && d1 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            v2[t] = (v_ok && d2 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            v3[t] = (v_ok && d3 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
        }
#endif

        if (sw == 0u) {
            qsa_wmma_float8 sum3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                sum3[e] = sc[e]
                        + sc_v[(1u * 32u + lane) * 8u + (unsigned int)e]
                        + sc_v[(2u * 32u + lane) * 8u + (unsigned int)e]
                        + sc_v[(3u * 32u + lane) * 8u + (unsigned int)e];
            }
            float al_loc = 1.0f;
            qsa_wmma_half16 p16;
            qsa_wp_softmax_blk4_f16(sum3, hit4, scale, cm, cl, al_loc, p16);
#if defined(__gfx1200__) || defined(__gfx1201__)
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                hi_v[r * 16u + parity * 8u + (unsigned int)t] = p16[t];
            }
#else
            if (parity == 0u) {
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    hi_v[r * 16u + (unsigned int)t] = p16[t];
                }
            }
#endif
            al_view[lane] = al_loc;
        }
        __syncthreads();

        float al_all = al_view[lane];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            a0[e] *= al_all;
            a1[e] *= al_all;
            a2[e] *= al_all;
            a3[e] *= al_all;
        }
#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 p_frag;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            p_frag[t] = hi_v[r * 16u + parity * 8u + (unsigned int)t];
        }
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v0, p_frag, a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v1, p_frag, a1);
        a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v2, p_frag, a2);
        a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v3, p_frag, a3);
#else
        qsa_wmma_half16 p_frag;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            p_frag[t] = hi_v[r * 16u + (unsigned int)t];
        }
        {
            qsa_wmma_half16 vt;
            unsigned int d0 = (sw * 4u + 0u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int blk_in_4 = (unsigned int)t >> 2u;
                int vb = (blk_in_4 < 2u) ? ((blk_in_4 == 0u) ? b0 : b1) : ((blk_in_4 == 2u) ? b2 : b3);
                unsigned int vc = (unsigned int)vb * 4u + ((unsigned int)t & 3u);
                bool v_ok = ((chunk + blk_in_4) < u_len) && (vc < max_cells) && (d0 < head_dim);
                vt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vt, p_frag, a0);

            unsigned int d1 = (sw * 4u + 1u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int blk_in_4 = (unsigned int)t >> 2u;
                int vb = (blk_in_4 < 2u) ? ((blk_in_4 == 0u) ? b0 : b1) : ((blk_in_4 == 2u) ? b2 : b3);
                unsigned int vc = (unsigned int)vb * 4u + ((unsigned int)t & 3u);
                bool v_ok = ((chunk + blk_in_4) < u_len) && (vc < max_cells) && (d1 < head_dim);
                vt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            }
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vt, p_frag, a1);

            unsigned int d2 = (sw * 4u + 2u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int blk_in_4 = (unsigned int)t >> 2u;
                int vb = (blk_in_4 < 2u) ? ((blk_in_4 == 0u) ? b0 : b1) : ((blk_in_4 == 2u) ? b2 : b3);
                unsigned int vc = (unsigned int)vb * 4u + ((unsigned int)t & 3u);
                bool v_ok = ((chunk + blk_in_4) < u_len) && (vc < max_cells) && (d2 < head_dim);
                vt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            }
            a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vt, p_frag, a2);

            unsigned int d3 = (sw * 4u + 3u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int blk_in_4 = (unsigned int)t >> 2u;
                int vb = (blk_in_4 < 2u) ? ((blk_in_4 == 0u) ? b0 : b1) : ((blk_in_4 == 2u) ? b2 : b3);
                unsigned int vc = (unsigned int)vb * 4u + ((unsigned int)t & 3u);
                bool v_ok = ((chunk + blk_in_4) < u_len) && (vc < max_cells) && (d3 < head_dim);
                vt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
            }
            a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vt, p_frag, a3);
        }
#endif
    }

    // Causal tail block (`comp0 = (pos_0 + tok0) / 4`): attend tokens 0..my_q_in_4 in comp0
    // (for `has_qsa != 0`, `qt == 3` already handles `comp0` in the main loop iff selected).
    unsigned int comp0 = (pos_0 + tok0) >> 2u;
    unsigned int tail_cnt = my_q_in_4 + 1u;
    unsigned int tail_mask = (has_qsa != 0u && my_q_in_4 == 3u) ? 0u : ((1u << tail_cnt) - 1u);
    if (tail_cnt > 0u) {
        unsigned int tk_cell = comp0 * 4u + mem_in_chunk;
        bool tk_ok = (slot_in_chunk == 0u) && (tk_cell < max_cells);
        qsa_wmma_float8 tsc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 tk0, tk1, tk2, tk3;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned int k_off = parity * 8u + (unsigned int)t;
            unsigned int d0 = (sw * 4u + 0u) * 16u + k_off;
            unsigned int d1 = (sw * 4u + 1u) * 16u + k_off;
            unsigned int d2 = (sw * 4u + 2u) * 16u + k_off;
            unsigned int d3 = (sw * 4u + 3u) * 16u + k_off;
            tk0[t] = (tk_ok && d0 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            tk1[t] = (tk_ok && d1 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            tk2[t] = (tk_ok && d2 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            tk3[t] = (tk_ok && d3 < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
        }
        tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tk0, q0, tsc);
        tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tk1, q1, tsc);
        tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tk2, q2, tsc);
        tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tk3, q3, tsc);
#else
        {
            qsa_wmma_half16 tkt;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 0u) * 16u + (unsigned int)t;
                tkt[t] = (tk_ok && d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tkt, q0, tsc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 1u) * 16u + (unsigned int)t;
                tkt[t] = (tk_ok && d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tkt, q1, tsc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 2u) * 16u + (unsigned int)t;
                tkt[t] = (tk_ok && d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tkt, q2, tsc);
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int d = (sw * 4u + 3u) * 16u + (unsigned int)t;
                tkt[t] = (tk_ok && d < head_dim) ? qsa_quad_read_kv_elem(kq_past, ks_past, kq_new, ks_new, tk_cell, pos_0, n_kv, kvh, head_dim, groups, group_size, d) : (_Float16)0.0f;
            }
            tsc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tkt, q3, tsc);
        }
#endif
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            sc_v[(sw * 32u + lane) * 8u + (unsigned int)e] = tsc[e];
        }
        __syncthreads();

#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 tv0, tv1, tv2, tv3;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned int kv_tok = parity * 8u + (unsigned int)t;
            unsigned int vc = comp0 * 4u + kv_tok;
            bool v_ok = (kv_tok < 4u) && (vc < max_cells);
            unsigned int d0 = (sw * 4u + 0u) * 16u + r;
            unsigned int d1 = (sw * 4u + 1u) * 16u + r;
            unsigned int d2 = (sw * 4u + 2u) * 16u + r;
            unsigned int d3 = (sw * 4u + 3u) * 16u + r;
            tv0[t] = (v_ok && d0 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            tv1[t] = (v_ok && d1 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            tv2[t] = (v_ok && d2 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            tv3[t] = (v_ok && d3 < head_dim) ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
        }
#endif

        if (sw == 0u) {
            qsa_wmma_float8 tsum3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                tsum3[e] = tsc[e]
                         + sc_v[(1u * 32u + lane) * 8u + (unsigned int)e]
                         + sc_v[(2u * 32u + lane) * 8u + (unsigned int)e]
                         + sc_v[(3u * 32u + lane) * 8u + (unsigned int)e];
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            // On gfx12 w32 WMMA, parity=0 holds M=0..3 in e=0..3; parity=1 holds M=8..15 (unused).
            float s0 = (parity == 0u && (tail_mask & 1u)) ? tsum3[0] : -1.0e30f;
            float s1 = (parity == 0u && (tail_mask & 2u)) ? tsum3[1] : -1.0e30f;
            float s2 = (parity == 0u && (tail_mask & 4u)) ? tsum3[2] : -1.0e30f;
            float s3 = (parity == 0u && (tail_mask & 8u)) ? tsum3[3] : -1.0e30f;
            float m_loc = (parity == 0u) ? fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)) : -1.0e30f;
            float m_peer = QSA_SHFL_XOR(m_loc, 16);
            float nm = fmaxf(cm, fmaxf(m_loc, m_peer));
            float p0 = (parity == 0u && (tail_mask & 1u)) ? expf((s0 - nm) * scale) : 0.0f;
            float p1 = (parity == 0u && (tail_mask & 2u)) ? expf((s1 - nm) * scale) : 0.0f;
            float p2 = (parity == 0u && (tail_mask & 4u)) ? expf((s2 - nm) * scale) : 0.0f;
            float p3 = (parity == 0u && (tail_mask & 8u)) ? expf((s3 - nm) * scale) : 0.0f;
            float s_loc = (p0 + p1) + (p2 + p3);
            float s_peer = QSA_SHFL_XOR(s_loc, 16);
            float al_loc = (cl > 0.0f) ? expf((cm - nm) * scale) : 0.0f;
            cl = cl * al_loc + (s_loc + s_peer);
            cm = nm;
            if (parity == 0u) {
                hi_v[r * 16u + 0u] = (_Float16)p0;
                hi_v[r * 16u + 1u] = (_Float16)p1;
                hi_v[r * 16u + 2u] = (_Float16)p2;
                hi_v[r * 16u + 3u] = (_Float16)p3;
                #pragma unroll
                for (int t = 4; t < 16; ++t) {
                    hi_v[r * 16u + (unsigned int)t] = (_Float16)0.0f;
                }
            }
#else
            // Build per-token hit4 byte mask for block 0 of tail chunk (tokens 0..3).
            unsigned int thit = 0u;
            if (parity == 0u) {
                if (tail_mask & 1u) thit |= 0x000000FFu; // tok 0 (e=0)
                if (tail_mask & 4u) thit |= 0x0000FF00u; // tok 2 (e=2)
            } else {
                if (tail_mask & 2u) thit |= 0x000000FFu; // tok 1 (e=0)
                if (tail_mask & 8u) thit |= 0x0000FF00u; // tok 3 (e=2)
            }
            // Pack exact 4-token softmax into hit4 byte lanes.
            unsigned int t_ok0 = (thit & 0x000000FFu) != 0u;
            unsigned int t_ok1 = (thit & 0x0000FF00u) != 0u;
            float s0 = t_ok0 ? tsum3[0] : -1.0e30f;
            float s1 = t_ok1 ? tsum3[1] : -1.0e30f;
            float m_loc = fmaxf(s0, s1);
            float m_peer = QSA_SHFL_XOR(m_loc, 16);
            float nm = fmaxf(cm, fmaxf(m_loc, m_peer));
            float p0 = t_ok0 ? expf((s0 - nm) * scale) : 0.0f;
            float p1 = t_ok1 ? expf((s1 - nm) * scale) : 0.0f;
            float s_loc = p0 + p1;
            float s_peer = QSA_SHFL_XOR(s_loc, 16);
            float al_loc = (cl > 0.0f) ? expf((cm - nm) * scale) : 0.0f;
            cl = cl * al_loc + (s_loc + s_peer);
            cm = nm;
            float p0_peer = QSA_SHFL_XOR(p0, 16);
            float p1_peer = QSA_SHFL_XOR(p1, 16);
            if (parity == 0u) {
                hi_v[r * 16u + 0u] = (_Float16)p0;
                hi_v[r * 16u + 1u] = (_Float16)p0_peer;
                hi_v[r * 16u + 2u] = (_Float16)p1;
                hi_v[r * 16u + 3u] = (_Float16)p1_peer;
                #pragma unroll
                for (int t = 4; t < 16; ++t) {
                    hi_v[r * 16u + (unsigned int)t] = (_Float16)0.0f;
                }
            }
#endif
            al_view[lane] = al_loc;
            sc_v[lane] = cl;
        }
        __syncthreads();

        float tal = al_view[lane];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            a0[e] *= tal;
            a1[e] *= tal;
            a2[e] *= tal;
            a3[e] *= tal;
        }
#if defined(__gfx1200__) || defined(__gfx1201__)
        qsa_wmma_half8 tp_frag;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            tp_frag[t] = hi_v[r * 16u + parity * 8u + (unsigned int)t];
        }
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tv0, tp_frag, a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tv1, tp_frag, a1);
        a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tv2, tp_frag, a2);
        a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tv3, tp_frag, a3);
#else
        qsa_wmma_half16 tp_frag;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            tp_frag[t] = hi_v[r * 16u + (unsigned int)t];
        }
        {
            qsa_wmma_half16 tvt;
            unsigned int d0 = (sw * 4u + 0u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int vc = comp0 * 4u + (unsigned int)t;
                bool v_ok = (t < 4) && (vc < max_cells) && (d0 < head_dim);
                tvt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d0) : (_Float16)0.0f;
            }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tvt, tp_frag, a0);

            unsigned int d1 = (sw * 4u + 1u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int vc = comp0 * 4u + (unsigned int)t;
                bool v_ok = (t < 4) && (vc < max_cells) && (d1 < head_dim);
                tvt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d1) : (_Float16)0.0f;
            }
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tvt, tp_frag, a1);

            unsigned int d2 = (sw * 4u + 2u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int vc = comp0 * 4u + (unsigned int)t;
                bool v_ok = (t < 4) && (vc < max_cells) && (d2 < head_dim);
                tvt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d2) : (_Float16)0.0f;
            }
            a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tvt, tp_frag, a2);

            unsigned int d3 = (sw * 4u + 3u) * 16u + r;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                unsigned int vc = comp0 * 4u + (unsigned int)t;
                bool v_ok = (t < 4) && (vc < max_cells) && (d3 < head_dim);
                tvt[t] = v_ok ? qsa_quad_read_kv_elem(vq_past, vs_past, vq_new, vs_new, vc, pos_0, n_kv, kvh, head_dim, groups, group_size, d3) : (_Float16)0.0f;
            }
            a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tvt, tp_frag, a3);
        }
#endif
    }

    __syncthreads();
    float l_fin = sc_v[lane];
    float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
    // Barrier before `flush_half` overwrites `sc_v` via `st_v` (`sw == 0`).
    __syncthreads();
    float* out_f32 = reinterpret_cast<float*>(base + out_byte_off);
    unsigned int my_tok_a = tok0 + wg_sub * 2u;
    unsigned int my_tok_b = my_tok_a + 1u;

    auto flush_half = [&](qsa_wmma_float8 acc, unsigned int h_idx) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            unsigned int m = parity * 8u + (unsigned int)e;
#else
            unsigned int m = parity + (unsigned int)(e * 2);
#endif
            st_v[r * 16u + m] = acc[e] * inv_l;
        }
        __syncthreads();
        unsigned int d_base = (sw * 4u + h_idx) * 16u;
        if (lane < 16u) {
            unsigned int qh_loc = lane & 7u;
            unsigned int otok = (lane < 8u) ? my_tok_a : my_tok_b;
            if (qh_loc < q_per_kv && otok < real_len) {
                unsigned int oh = kvh * q_per_kv + qh_loc;
                float* dst = out_f32 + (otok * heads + oh) * head_dim + d_base;
                #pragma unroll
                for (unsigned int m = 0u; m < 16u; ++m) {
                    if (d_base + m < head_dim) {
                        dst[m] = st_v[lane * 16u + m];
                    }
                }
            }
        }
        __syncthreads();
    };

    flush_half(a0, 0u);
    flush_half(a1, 1u);
    flush_half(a2, 2u);
    flush_half(a3, 3u);
#else
    (void)arena; (void)q_byte_off; (void)past_k_byte_off; (void)past_v_byte_off;
    (void)k_aux_byte_off; (void)v_aux_byte_off; (void)stage_byte_off;
    (void)sel_byte_off; (void)ctrl_byte_off; (void)out_byte_off;
    (void)heads; (void)n_kv; (void)seq_q; (void)head_dim; (void)group_size;
    (void)sel_stride; (void)k_sel; (void)has_qsa; (void)is_int8; (void)max_cells;
    (void)scale_bits;
#endif
}
