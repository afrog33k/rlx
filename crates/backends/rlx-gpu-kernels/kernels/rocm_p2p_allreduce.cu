// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Pure-userspace 2-rank P2P-BAR AllReduce kernels for ROCm (gfx1201 / gfx1151):
//   - rocm_p2p_oneshot_2rank_f32:       exact FP32 one-shot push + local reduce
//   - rocm_p2p_oneshot_2rank_bf16:      BF16 I/O, FP32 accumulate one-shot
//   - rocm_p2p_ar_res_rmsnorm_2rank_f32: fused AllReduce + residual + RMSNorm
//   - rocm_p2p_oneshot_2rank_wht6_f32:  block-32 WHT + symmetric 6-bit packed wire
//
// Protocol (double-buffered, zero host sync between calls):
//   Each call passes a monotonically increasing `gen` (>= 1) and selects
//   `slot = gen & 1u`. Every workgroup `wg = blockIdx.x` independently:
//     1. Pushes its slice of `x_local` into `peer_stage[slot]` (posted PCIe write).
//     2. `__syncthreads()`, then thread 0 issues a system-scope release store
//        `peer_flags[wg] = gen` and spins with a system-scope acquire load on
//        `local_flags[wg]` until `(int)(val - gen) >= 0`.
//     3. `__syncthreads()`, then reads `local_stage[slot]` and combines with
//        `x_local` to write `out`.
//   Because Rank r cannot enter call `gen + 1` until call `gen` completes on its
//   stream, and call `gen` waits on `local_flags[wg] >= gen` (written by peer in
//   call `gen` after peer completed `gen - 1`), `slot = gen & 1u` is never
//   overwritten while the peer is still reading `slot ^ 1u`.

#define P2P_AR_BLOCK 256
#define P2P_AR_WHT32_INV_SQRT 0.17677669529663688f

#ifndef __HIP_MEMORY_SCOPE_SYSTEM
#define __HIP_MEMORY_SCOPE_SYSTEM 5
#endif

__device__ __forceinline__ void p2p_signal_release(unsigned int* flag_ptr, unsigned int gen) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
    __hip_atomic_store(flag_ptr, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system();
    *reinterpret_cast<volatile unsigned int*>(flag_ptr) = gen;
    __threadfence_system();
#endif
}

__device__ __forceinline__ void p2p_wait_acquire(const unsigned int* flag_ptr, unsigned int gen) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
    unsigned int val = __hip_atomic_load(
        const_cast<unsigned int*>(flag_ptr),
        __ATOMIC_ACQUIRE,
        __HIP_MEMORY_SCOPE_SYSTEM
    );
    while ((int)(val - gen) < 0) {
        __builtin_amdgcn_s_sleep(1);
        val = __hip_atomic_load(
            const_cast<unsigned int*>(flag_ptr),
            __ATOMIC_ACQUIRE,
            __HIP_MEMORY_SCOPE_SYSTEM
        );
    }
#else
    while ((int)(*reinterpret_cast<const volatile unsigned int*>(flag_ptr) - gen) < 0) {}
    __threadfence_system();
#endif
}

__device__ __forceinline__ unsigned short p2p_f32_to_bf16_rn(float v) {
    unsigned int u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float p2p_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short p2p_f32_to_f16_bits(float v) {
    _Float16 h = (_Float16)v;
    return *reinterpret_cast<const unsigned short*>(&h);
}

__device__ __forceinline__ float p2p_f16_bits_to_f32(unsigned short bits) {
    _Float16 h = *reinterpret_cast<const _Float16*>(&bits);
    return (float)h;
}

__device__ __forceinline__ float p2p_shfl_xor32(float v, int mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#endif
}

__device__ __forceinline__ float p2p_shfl_down32(float v, unsigned int delta) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
    return __shfl_down(v, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, v, delta, 32);
#endif
}

__device__ __forceinline__ float p2p_block_sum(
    float v,
    float* smem,
    unsigned int tid,
    unsigned int bsz
) {
    smem[tid] = v;
    __syncthreads();
    for (unsigned int off = bsz >> 1; off >= 32u; off >>= 1) {
        if (tid < off) {
            smem[tid] += smem[tid + off];
        }
        __syncthreads();
    }
    if (tid < 32u) {
        float w = (tid < bsz) ? smem[tid] : 0.0f;
        if (bsz > 16u) w += p2p_shfl_down32(w, 16u);
        if (bsz > 8u)  w += p2p_shfl_down32(w, 8u);
        if (bsz > 4u)  w += p2p_shfl_down32(w, 4u);
        if (bsz > 2u)  w += p2p_shfl_down32(w, 2u);
        if (bsz > 1u)  w += p2p_shfl_down32(w, 1u);
        if (tid == 0u) smem[0] = w;
    }
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

// 1. Exact FP32 one-shot 2-rank P2P AllReduce (in-place or out-of-place).
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_oneshot_2rank_f32(
    const float* __restrict__ x_local,
    float* __restrict__ out,
    float* __restrict__ local_stage,
    float* __restrict__ peer_stage,
    unsigned int* __restrict__ local_flags,
    unsigned int* __restrict__ peer_flags,
    unsigned int n,
    unsigned int gen,
    unsigned int slot_elems
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;

    unsigned long long slot_off = (unsigned long long)(gen & 1u) * (unsigned long long)slot_elems;
    float* l_buf = local_stage + slot_off;
    float* p_buf = peer_stage + slot_off;

    unsigned int chunks = (n + 3u) >> 2u;
    unsigned int chunk_per_wg = (chunks + num_wgs - 1u) / num_wgs;
    unsigned int c_start = wg * chunk_per_wg;
    unsigned int c_end = c_start + chunk_per_wg;
    if (c_end > chunks) c_end = chunks;
    unsigned int start = c_start << 2u;
    unsigned int end = c_end << 2u;
    if (start > n) start = n;
    if (end > n) end = n;

    bool aligned16 = ((((unsigned long long)x_local | (unsigned long long)out |
                        (unsigned long long)l_buf | (unsigned long long)p_buf) & 15ull) == 0ull);

    if (aligned16) {
        unsigned int full_end = end >> 2u;
        for (unsigned int c = c_start + tid; c < full_end; c += bsz) {
            reinterpret_cast<float4*>(p_buf)[c] = reinterpret_cast<const float4*>(x_local)[c];
        }
        unsigned int tail_start = full_end << 2u;
        if (tail_start < start) tail_start = start;
        for (unsigned int i = tail_start + tid; i < end; i += bsz) {
            p_buf[i] = x_local[i];
        }
    } else {
        for (unsigned int i = start + tid; i < end; i += bsz) {
            p_buf[i] = x_local[i];
        }
    }

    __syncthreads();
    if (tid == 0u) {
        p2p_signal_release(peer_flags + wg, gen);
        p2p_wait_acquire(local_flags + wg, gen);
    }
    __syncthreads();

    if (aligned16) {
        unsigned int full_end = end >> 2u;
        for (unsigned int c = c_start + tid; c < full_end; c += bsz) {
            float4 a = reinterpret_cast<const float4*>(x_local)[c];
            float4 b = reinterpret_cast<const float4*>(l_buf)[c];
            float4 s;
            s.x = a.x + b.x;
            s.y = a.y + b.y;
            s.z = a.z + b.z;
            s.w = a.w + b.w;
            reinterpret_cast<float4*>(out)[c] = s;
        }
        unsigned int tail_start = full_end << 2u;
        if (tail_start < start) tail_start = start;
        for (unsigned int i = tail_start + tid; i < end; i += bsz) {
            out[i] = x_local[i] + l_buf[i];
        }
    } else {
        for (unsigned int i = start + tid; i < end; i += bsz) {
            out[i] = x_local[i] + l_buf[i];
        }
    }
}

// 2. BF16 I/O, FP32 accumulate one-shot 2-rank P2P AllReduce.
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_oneshot_2rank_bf16(
    const unsigned short* __restrict__ x_local,
    unsigned short* __restrict__ out,
    unsigned short* __restrict__ local_stage,
    unsigned short* __restrict__ peer_stage,
    unsigned int* __restrict__ local_flags,
    unsigned int* __restrict__ peer_flags,
    unsigned int n,
    unsigned int gen,
    unsigned int slot_elems
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;

    unsigned long long slot_off = (unsigned long long)(gen & 1u) * (unsigned long long)slot_elems;
    unsigned short* l_buf = local_stage + slot_off;
    unsigned short* p_buf = peer_stage + slot_off;

    unsigned int chunks = (n + 7u) >> 3u;
    unsigned int chunk_per_wg = (chunks + num_wgs - 1u) / num_wgs;
    unsigned int c_start = wg * chunk_per_wg;
    unsigned int c_end = c_start + chunk_per_wg;
    if (c_end > chunks) c_end = chunks;
    unsigned int start = c_start << 3u;
    unsigned int end = c_end << 3u;
    if (start > n) start = n;
    if (end > n) end = n;

    bool aligned16 = ((((unsigned long long)x_local | (unsigned long long)out |
                        (unsigned long long)l_buf | (unsigned long long)p_buf) & 15ull) == 0ull);

    if (aligned16) {
        unsigned int full_end = end >> 3u;
        for (unsigned int c = c_start + tid; c < full_end; c += bsz) {
            reinterpret_cast<uint4*>(p_buf)[c] = reinterpret_cast<const uint4*>(x_local)[c];
        }
        unsigned int tail_start = full_end << 3u;
        if (tail_start < start) tail_start = start;
        for (unsigned int i = tail_start + tid; i < end; i += bsz) {
            p_buf[i] = x_local[i];
        }
    } else {
        for (unsigned int i = start + tid; i < end; i += bsz) {
            p_buf[i] = x_local[i];
        }
    }

    __syncthreads();
    if (tid == 0u) {
        p2p_signal_release(peer_flags + wg, gen);
        p2p_wait_acquire(local_flags + wg, gen);
    }
    __syncthreads();

    if (aligned16) {
        unsigned int full_end = end >> 3u;
        for (unsigned int c = c_start + tid; c < full_end; c += bsz) {
            uint4 a = reinterpret_cast<const uint4*>(x_local)[c];
            uint4 b = reinterpret_cast<const uint4*>(l_buf)[c];
            uint4 r;
            unsigned int a_arr[4] = { a.x, a.y, a.z, a.w };
            unsigned int b_arr[4] = { b.x, b.y, b.z, b.w };
            unsigned int r_arr[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a0 = __uint_as_float((a_arr[k] & 0xffffu) << 16);
                float b0 = __uint_as_float((b_arr[k] & 0xffffu) << 16);
                float a1 = __uint_as_float(a_arr[k] & 0xffff0000u);
                float b1 = __uint_as_float(b_arr[k] & 0xffff0000u);
                unsigned short s0 = p2p_f32_to_bf16_rn(a0 + b0);
                unsigned short s1 = p2p_f32_to_bf16_rn(a1 + b1);
                r_arr[k] = (unsigned int)s0 | (((unsigned int)s1) << 16);
            }
            r.x = r_arr[0];
            r.y = r_arr[1];
            r.z = r_arr[2];
            r.w = r_arr[3];
            reinterpret_cast<uint4*>(out)[c] = r;
        }
        unsigned int tail_start = full_end << 3u;
        if (tail_start < start) tail_start = start;
        for (unsigned int i = tail_start + tid; i < end; i += bsz) {
            float s = p2p_bf16_to_f32(x_local[i]) + p2p_bf16_to_f32(l_buf[i]);
            out[i] = p2p_f32_to_bf16_rn(s);
        }
    } else {
        for (unsigned int i = start + tid; i < end; i += bsz) {
            float s = p2p_bf16_to_f32(x_local[i]) + p2p_bf16_to_f32(l_buf[i]);
            out[i] = p2p_f32_to_bf16_rn(s);
        }
    }
}

// 3. Fused AllReduce(x_local, x_peer) + residual + RMSNorm in one launch.
//    Shape: [rows, hidden]. Optional `beta` (nullable) and `res_out` (nullable;
//    if non-null, writes `x_local + x_peer + residual` to `res_out`).
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_ar_res_rmsnorm_2rank_f32(
    const float* __restrict__ x_local,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ norm_out,
    float* __restrict__ res_out,
    float* __restrict__ local_stage,
    float* __restrict__ peer_stage,
    unsigned int* __restrict__ local_flags,
    unsigned int* __restrict__ peer_flags,
    unsigned int rows,
    unsigned int hidden,
    float eps,
    unsigned int gen,
    unsigned int slot_elems
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;

    unsigned long long slot_off = (unsigned long long)(gen & 1u) * (unsigned long long)slot_elems;
    float* l_buf = local_stage + slot_off;
    float* p_buf = peer_stage + slot_off;

    bool vec_row = ((hidden & 3u) == 0u) &&
                   ((((unsigned long long)x_local | (unsigned long long)p_buf) & 15ull) == 0ull);
    unsigned int row_chunks = hidden >> 2u;

    for (unsigned int r = wg; r < rows; r += num_wgs) {
        unsigned long long row_off = (unsigned long long)r * (unsigned long long)hidden;
        if (vec_row) {
            const float4* src = reinterpret_cast<const float4*>(x_local + row_off);
            float4* dst = reinterpret_cast<float4*>(p_buf + row_off);
            for (unsigned int c = tid; c < row_chunks; c += bsz) {
                dst[c] = src[c];
            }
        } else {
            for (unsigned int c = tid; c < hidden; c += bsz) {
                p_buf[row_off + c] = x_local[row_off + c];
            }
        }
    }

    __syncthreads();
    if (tid == 0u) {
        p2p_signal_release(peer_flags + wg, gen);
        p2p_wait_acquire(local_flags + wg, gen);
    }
    __syncthreads();

    __shared__ float smem[P2P_AR_BLOCK];
    float n_inv = 1.0f / (float)hidden;
    float* sum_buf = (res_out != nullptr) ? res_out : norm_out;
    bool has_beta = (beta != nullptr);

    for (unsigned int r = wg; r < rows; r += num_wgs) {
        unsigned long long row_off = (unsigned long long)r * (unsigned long long)hidden;
        float local_ss = 0.0f;
        for (unsigned int c = tid; c < hidden; c += bsz) {
            unsigned long long idx = row_off + c;
            float v = x_local[idx] + l_buf[idx] + residual[idx];
            sum_buf[idx] = v;
            local_ss += v * v;
        }
        float ss = p2p_block_sum(local_ss, smem, tid, bsz);
        float inv_rms = 1.0f / sqrtf(ss * n_inv + eps);

        for (unsigned int c = tid; c < hidden; c += bsz) {
            unsigned long long idx = row_off + c;
            float v = sum_buf[idx];
            float y = v * inv_rms * gamma[c];
            if (has_beta) y += beta[c];
            norm_out[idx] = y;
        }
    }
}

// 4. Block-32 Walsh-Hadamard + symmetric 6-bit packed wire 2-rank AllReduce.
//    Wire layout per slot:
//      [0 .. scales_bytes):             total_blocks * uint16_t FP16 block scales
//      [scales_bytes .. slot_bytes):    total_blocks * 6 * uint32_t (4 x 6-bit per 3 bytes)
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_oneshot_2rank_wht6_f32(
    const float* __restrict__ x_local,
    float* __restrict__ out,
    unsigned char* __restrict__ local_stage,
    unsigned char* __restrict__ peer_stage,
    unsigned int* __restrict__ local_flags,
    unsigned int* __restrict__ peer_flags,
    unsigned int n,
    unsigned int gen,
    unsigned int slot_bytes
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;

    unsigned int total_blocks = (n + 31u) >> 5u;
    unsigned int scales_bytes = (total_blocks * 2u + 3u) & ~3u;

    unsigned long long slot_off = (unsigned long long)(gen & 1u) * (unsigned long long)slot_bytes;
    unsigned char* l_slot = local_stage + slot_off;
    unsigned char* p_slot = peer_stage + slot_off;

    const unsigned short* l_scales = reinterpret_cast<const unsigned short*>(l_slot);
    const unsigned int* l_codes = reinterpret_cast<const unsigned int*>(l_slot + scales_bytes);
    unsigned short* p_scales = reinterpret_cast<unsigned short*>(p_slot);
    unsigned int* p_codes = reinterpret_cast<unsigned int*>(p_slot + scales_bytes);

    unsigned int blocks_per_wg = (total_blocks + num_wgs - 1u) / num_wgs;
    unsigned int b_start = wg * blocks_per_wg;
    unsigned int b_end = b_start + blocks_per_wg;
    if (b_end > total_blocks) b_end = total_blocks;

    __shared__ unsigned int s_q[P2P_AR_BLOCK];
    __shared__ float s_sc[8];

    // Phase 1: WHT32 -> symmetric 6-bit quantize -> pack 4 values / 3 bytes -> push to peer.
    for (unsigned int b_base = b_start; b_base < b_end; b_base += 8u) {
        unsigned int b = b_base + warp_id;
        bool active = b < b_end;

        unsigned int idx = (b << 5u) + lane;
        float y = (active && idx < n) ? x_local[idx] : 0.0f;

        #pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float p = p2p_shfl_xor32(y, mask);
            y = ((lane & (unsigned int)mask) != 0u) ? (p - y) : (y + p);
        }
        y *= P2P_AR_WHT32_INV_SQRT;

        float amax = fabsf(y);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float o = p2p_shfl_xor32(amax, mask);
            if (o > amax) amax = o;
        }
        float scale_raw = amax * (1.0f / 31.0f);
        unsigned short scale_h = p2p_f32_to_f16_bits(scale_raw);
        float scale_q = p2p_f16_bits_to_f32(scale_h);
        float inv_scale = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;
        int q = (int)rintf(y * inv_scale);
        if (q < -31) q = -31;
        if (q > 31) q = 31;
        s_q[tid] = (unsigned int)(q + 31);
        __syncthreads();

        if (active) {
            if (lane == 0u) {
                p_scales[b] = scale_h;
            }
            if (lane < 6u) {
                unsigned int base = (warp_id << 5u) + ((lane >= 3u) ? 16u : 0u);
                unsigned int m3 = (lane >= 3u) ? (lane - 3u) : lane;
                unsigned int w;
                if (m3 == 0u) {
                    w = s_q[base + 0u]
                      | (s_q[base + 1u] << 6u)
                      | (s_q[base + 2u] << 12u)
                      | (s_q[base + 3u] << 18u)
                      | (s_q[base + 4u] << 24u)
                      | (s_q[base + 5u] << 30u);
                } else if (m3 == 1u) {
                    w = (s_q[base + 5u] >> 2u)
                      | (s_q[base + 6u] << 4u)
                      | (s_q[base + 7u] << 10u)
                      | (s_q[base + 8u] << 16u)
                      | (s_q[base + 9u] << 22u)
                      | (s_q[base + 10u] << 28u);
                } else {
                    w = (s_q[base + 10u] >> 4u)
                      | (s_q[base + 11u] << 2u)
                      | (s_q[base + 12u] << 8u)
                      | (s_q[base + 13u] << 14u)
                      | (s_q[base + 14u] << 20u)
                      | (s_q[base + 15u] << 26u);
                }
                p_codes[(unsigned long long)b * 6ull + lane] = w;
            }
        }
        __syncthreads();
    }

    // Phase 2: per-WG system-scope release/acquire handshake.
    if (tid == 0u) {
        p2p_signal_release(peer_flags + wg, gen);
        p2p_wait_acquire(local_flags + wg, gen);
    }
    __syncthreads();

    // Phase 3: unpack -> dequant -> inverse WHT32 -> add x_local -> store out.
    for (unsigned int b_base = b_start; b_base < b_end; b_base += 8u) {
        unsigned int b = b_base + warp_id;
        bool active = b < b_end;
        if (active) {
            if (lane < 6u) {
                s_q[warp_id * 6u + lane] = l_codes[(unsigned long long)b * 6ull + lane];
            }
            if (lane == 0u) {
                s_sc[warp_id] = p2p_f16_bits_to_f32(l_scales[b]);
            }
        }
        __syncthreads();

        if (active) {
            unsigned int bit_off = lane * 6u;
            unsigned int w_idx = bit_off >> 5u;
            unsigned int sh = bit_off & 31u;
            unsigned int w0 = s_q[warp_id * 6u + w_idx];
            unsigned int u = (w0 >> sh) & 63u;
            if (sh > 26u) {
                unsigned int w1 = s_q[warp_id * 6u + w_idx + 1u];
                u |= (w1 << (32u - sh)) & 63u;
            }
            float y_hat = (float)((int)u - 31) * s_sc[warp_id];

            #pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float p = p2p_shfl_xor32(y_hat, mask);
                y_hat = ((lane & (unsigned int)mask) != 0u) ? (p - y_hat) : (y_hat + p);
            }
            float x_peer_hat = y_hat * P2P_AR_WHT32_INV_SQRT;

            unsigned int idx = (b << 5u) + lane;
            if (idx < n) {
                out[idx] = x_local[idx] + x_peer_hat;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Wave 3A: Pull Zero-CU SDMA AllReduce local-VRAM-only kernels.
// CUs NEVER read/write across PCIe BAR and NEVER spin-wait on flags;
// cross-rank transport is performed on `ar_stream` via `hipMemcpyPeerAsync`
// synchronized purely with `hipEventRecord` / `hipStreamWaitEvent`.
// ---------------------------------------------------------------------------

// 5. Local-VRAM WHT6 encode: `x_local[n]` (f32) -> `local_tx` packed buffer.
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_wht6_pack_local_f32(
    const float* __restrict__ x_local,
    unsigned char* __restrict__ local_tx,
    unsigned int n
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;

    unsigned int total_blocks = (n + 31u) >> 5u;
    unsigned int scales_bytes = (total_blocks * 2u + 3u) & ~3u;

    unsigned short* tx_scales = reinterpret_cast<unsigned short*>(local_tx);
    unsigned int* tx_codes = reinterpret_cast<unsigned int*>(local_tx + scales_bytes);

    __shared__ unsigned int s_q[P2P_AR_BLOCK];

    for (unsigned int b_base = wg * 8u; b_base < total_blocks; b_base += num_wgs * 8u) {
        unsigned int b = b_base + warp_id;
        bool active = b < total_blocks;

        unsigned int idx = (b << 5u) + lane;
        float y = (active && idx < n) ? x_local[idx] : 0.0f;

        #pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float p = p2p_shfl_xor32(y, mask);
            y = ((lane & (unsigned int)mask) != 0u) ? (p - y) : (y + p);
        }
        y *= P2P_AR_WHT32_INV_SQRT;

        float amax = fabsf(y);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float o = p2p_shfl_xor32(amax, mask);
            if (o > amax) amax = o;
        }
        float scale_raw = amax * (1.0f / 31.0f);
        unsigned short scale_h = p2p_f32_to_f16_bits(scale_raw);
        float scale_q = p2p_f16_bits_to_f32(scale_h);
        float inv_scale = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;
        int q = (int)rintf(y * inv_scale);
        if (q < -31) q = -31;
        if (q > 31) q = 31;
        s_q[tid] = (unsigned int)(q + 31);
        __syncthreads();

        if (active) {
            if (lane == 0u) {
                tx_scales[b] = scale_h;
            }
            if (lane < 6u) {
                unsigned int base = (warp_id << 5u) + ((lane >= 3u) ? 16u : 0u);
                unsigned int m3 = (lane >= 3u) ? (lane - 3u) : lane;
                unsigned int w;
                if (m3 == 0u) {
                    w = s_q[base + 0u]
                      | (s_q[base + 1u] << 6u)
                      | (s_q[base + 2u] << 12u)
                      | (s_q[base + 3u] << 18u)
                      | (s_q[base + 4u] << 24u)
                      | (s_q[base + 5u] << 30u);
                } else if (m3 == 1u) {
                    w = (s_q[base + 5u] >> 2u)
                      | (s_q[base + 6u] << 4u)
                      | (s_q[base + 7u] << 10u)
                      | (s_q[base + 8u] << 16u)
                      | (s_q[base + 9u] << 22u)
                      | (s_q[base + 10u] << 28u);
                } else {
                    w = (s_q[base + 10u] >> 4u)
                      | (s_q[base + 11u] << 2u)
                      | (s_q[base + 12u] << 8u)
                      | (s_q[base + 13u] << 14u)
                      | (s_q[base + 14u] << 20u)
                      | (s_q[base + 15u] << 26u);
                }
                tx_codes[(unsigned long long)b * 6ull + lane] = w;
            }
        }
        __syncthreads();
    }
}

// 6. Local-VRAM WHT6 decode from `peer_rx` + sum with `x_local` -> `out`.
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_wht6_unpack_add_local_f32(
    const float* __restrict__ x_local,
    const unsigned char* __restrict__ peer_rx,
    float* __restrict__ out,
    unsigned int n
) {
    unsigned int wg = blockIdx.x;
    unsigned int num_wgs = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;

    unsigned int total_blocks = (n + 31u) >> 5u;
    unsigned int scales_bytes = (total_blocks * 2u + 3u) & ~3u;

    const unsigned short* rx_scales = reinterpret_cast<const unsigned short*>(peer_rx);
    const unsigned int* rx_codes = reinterpret_cast<const unsigned int*>(peer_rx + scales_bytes);

    __shared__ unsigned int s_q[8 * 6];
    __shared__ float s_sc[8];

    for (unsigned int b_base = wg * 8u; b_base < total_blocks; b_base += num_wgs * 8u) {
        unsigned int b = b_base + warp_id;
        bool active = b < total_blocks;
        if (active) {
            if (lane < 6u) {
                s_q[warp_id * 6u + lane] = rx_codes[(unsigned long long)b * 6ull + lane];
            }
            if (lane == 0u) {
                s_sc[warp_id] = p2p_f16_bits_to_f32(rx_scales[b]);
            }
        }
        __syncthreads();

        if (active) {
            unsigned int bit_off = lane * 6u;
            unsigned int w_idx = bit_off >> 5u;
            unsigned int sh = bit_off & 31u;
            unsigned int w0 = s_q[warp_id * 6u + w_idx];
            unsigned int u = (w0 >> sh) & 63u;
            if (sh > 26u) {
                unsigned int w1 = s_q[warp_id * 6u + w_idx + 1u];
                u |= (w1 << (32u - sh)) & 63u;
            }
            float y_hat = (float)((int)u - 31) * s_sc[warp_id];

            #pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float p = p2p_shfl_xor32(y_hat, mask);
                y_hat = ((lane & (unsigned int)mask) != 0u) ? (p - y_hat) : (y_hat + p);
            }
            float x_peer_hat = y_hat * P2P_AR_WHT32_INV_SQRT;

            unsigned int idx = (b << 5u) + lane;
            if (idx < n) {
                out[idx] = x_local[idx] + x_peer_hat;
            }
        }
        __syncthreads();
    }
}

// 7. Local-VRAM exact FP32 sum: `out = x_local + peer_rx`.
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_exact_add_local_f32(
    const float* __restrict__ x_local,
    const float* __restrict__ peer_rx,
    float* __restrict__ out,
    unsigned int n
) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;

    bool aligned16 = ((((unsigned long long)x_local | (unsigned long long)peer_rx |
                        (unsigned long long)out) & 15ull) == 0ull);
    if (aligned16) {
        unsigned int chunks = n >> 2u;
        for (unsigned int c = gid; c < chunks; c += stride) {
            float4 a = reinterpret_cast<const float4*>(x_local)[c];
            float4 b = reinterpret_cast<const float4*>(peer_rx)[c];
            float4 s;
            s.x = a.x + b.x;
            s.y = a.y + b.y;
            s.z = a.z + b.z;
            s.w = a.w + b.w;
            reinterpret_cast<float4*>(out)[c] = s;
        }
        for (unsigned int i = (chunks << 2u) + gid; i < n; i += stride) {
            out[i] = x_local[i] + peer_rx[i];
        }
    } else {
        for (unsigned int i = gid; i < n; i += stride) {
            out[i] = x_local[i] + peer_rx[i];
        }
    }
}

// 8. Local-VRAM exact BF16 sum (FP32 accumulate, RN BF16): `out = x_local + peer_rx`.
extern "C" __global__ void __launch_bounds__(256) rocm_p2p_exact_add_local_bf16(
    const unsigned short* __restrict__ x_local,
    const unsigned short* __restrict__ peer_rx,
    unsigned short* __restrict__ out,
    unsigned int n
) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;

    bool aligned16 = ((((unsigned long long)x_local | (unsigned long long)peer_rx |
                        (unsigned long long)out) & 15ull) == 0ull);
    if (aligned16) {
        unsigned int chunks = n >> 3u;
        for (unsigned int c = gid; c < chunks; c += stride) {
            uint4 a = reinterpret_cast<const uint4*>(x_local)[c];
            uint4 b = reinterpret_cast<const uint4*>(peer_rx)[c];
            uint4 r;
            unsigned int a_arr[4] = { a.x, a.y, a.z, a.w };
            unsigned int b_arr[4] = { b.x, b.y, b.z, b.w };
            unsigned int r_arr[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a0 = __uint_as_float((a_arr[k] & 0xffffu) << 16);
                float b0 = __uint_as_float((b_arr[k] & 0xffffu) << 16);
                float a1 = __uint_as_float(a_arr[k] & 0xffff0000u);
                float b1 = __uint_as_float(b_arr[k] & 0xffff0000u);
                unsigned short s0 = p2p_f32_to_bf16_rn(a0 + b0);
                unsigned short s1 = p2p_f32_to_bf16_rn(a1 + b1);
                r_arr[k] = (unsigned int)s0 | (((unsigned int)s1) << 16);
            }
            r.x = r_arr[0];
            r.y = r_arr[1];
            r.z = r_arr[2];
            r.w = r_arr[3];
            reinterpret_cast<uint4*>(out)[c] = r;
        }
        for (unsigned int i = (chunks << 3u) + gid; i < n; i += stride) {
            float s = p2p_bf16_to_f32(x_local[i]) + p2p_bf16_to_f32(peer_rx[i]);
            out[i] = p2p_f32_to_bf16_rn(s);
        }
    } else {
        for (unsigned int i = gid; i < n; i += stride) {
            float s = p2p_bf16_to_f32(x_local[i]) + p2p_bf16_to_f32(peer_rx[i]);
            out[i] = p2p_f32_to_bf16_rn(s);
        }
    }
}
