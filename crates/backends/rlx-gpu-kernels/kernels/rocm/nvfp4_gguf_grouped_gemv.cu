// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Fused dequant + GEMV over GGUF NVFP4 expert banks, for the decode shape of a grouped
// (MoE) matmul: one routed row is one expert, so row r is x[r] . W[ids[r]].
//
// The bank is ggml's `block_nvfp4` exactly as `dequant_gguf.cu` reads it (scheme 11):
// 36 bytes per 64 weights, `4 UE4M3 scales | 32 nibble bytes`; sub-block sb in 0..4, and
// byte `8 sb + j` holds weight `16 sb + j` in its low nibble and `16 sb + j + 8` in its
// high one. Nothing is re-packed.
//
// The primitives are Neon-2's, measured on this card at 94-97% of the cold-VRAM roof
// (docs/receipts/rlx-frontier-2026-11-30/nvfp4-kernels/README.md): one v_perm_b32 turns
// an E2M1 nibble pair into fp16x2, and v_dot2_f32_f16 multiplies and adds into f32.
// Activations are cast to fp16 (W4A16) and packed to match this layout's nibble pairing.
//
// The per-expert outer scale is not applied here: the graph multiplies the output.
//
// One entry per K (the sub-block loop is unrolled), each the same body by macro: a
// `__global__` function cannot be called from another, which a shared kernel template
// would need.

typedef __attribute__((ext_vector_type(2))) _Float16 f16x2;

__device__ __forceinline__ unsigned int pack_f16x2(float a, float b) {
    f16x2 h = { (_Float16)a, (_Float16)b };
    return *reinterpret_cast<unsigned int*>(&h);
}

// UE4M3 as `dequant_gguf.cu` decodes it: 0 and 0x7F are 0, the sign bit is ignored.
__device__ __forceinline__ float ue4m3(unsigned int e) {
    unsigned int ex = (e >> 3) & 15u, m = e & 7u;
    if (e == 0u || e == 0x7Fu) return 0.0f;
    if (ex == 0u) return (float)m * exp2f(-9.0f);
    return (1.0f + (float)m / 8.0f) * exp2f((float)((int)ex - 7));
}

// One byte's two nibble magnitudes to one fp16x2 by a single v_perm_b32 over the 8-entry
// table {0x00,0x38,0x3C,0x3E,0x40,0x42,0x44,0x46}, then the signs.
__device__ __forceinline__ unsigned int e2m1_pair(unsigned int sel, unsigned int sign_mask) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel) | sign_mask;
}

__device__ __forceinline__ float dot2(unsigned int a, unsigned int b, float c) {
    f16x2 va = *reinterpret_cast<const f16x2*>(&a);
    f16x2 vb = *reinterpret_cast<const f16x2*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, c, false);
}

// One 32-bit code word (4 GGUF bytes: nibble i of byte b is weight b low / b+8 high) against
// its 4 packed activation pairs x0..x3. Same four perm + dot2 pairs as Neon-2's
// `dot8_vperm_dot2`; only the activation pairing differs, to follow GGUF's nibble order.
__device__ __forceinline__ float dot8(
    unsigned int q, unsigned int x0, unsigned int x1, unsigned int x2, unsigned int x3
) {
    float sum = 0.0f;
    sum = dot2(e2m1_pair(((q << 8) & 0x07000700u) | 0x000C000Cu, (q << 12) & 0x80008000u), x0, sum);
    sum = dot2(e2m1_pair(((q << 4) & 0x07000700u) | 0x000C000Cu, (q << 8) & 0x80008000u), x1, sum);
    sum = dot2(e2m1_pair(( q       & 0x07000700u) | 0x000C000Cu, (q << 4) & 0x80008000u), x2, sum);
    sum = dot2(e2m1_pair(((q >> 4) & 0x07000700u) | 0x000C000Cu,  q       & 0x80008000u), x3, sum);
    return sum;
}

// Grid (ceil(n / 32), rows), 128 threads: 16 lane-groups of 8, each on two adjacent output
// rows of one routed row; a lane walks every 8th 16-weight sub-block of its rows.
#define NVFP4_GGUF_GROUPED_GEMV(K_DIM)                                                           \
    constexpr int SUBS = K_DIM / 16;                                                             \
    constexpr int ROW_BYTES = K_DIM / 64 * 36;                                                   \
    __shared__ unsigned int s_x[SUBS * 8];                                                       \
    const int r = blockIdx.y;                                                                    \
    const float* xr = arena + x_f32_off + (unsigned long long)r * K_DIM;                         \
    for (int p = threadIdx.x; p < SUBS * 8; p += 128) {                                          \
        const int sb = p >> 3, c = p & 7, a = c & 4, q = c & 3;                                  \
        const float* xs = xr + sb * 16 + a;                                                      \
        /* Word a of sub-block sb holds weights a..a+3 (low nibbles) and a+8..a+11 (high). */   \
        /* dot8 pairs nibbles (0,4),(1,5),(2,6),(3,7) of the word, i.e. here */                  \
        /* (a,a+2),(a+8,a+10),(a+1,a+3),(a+9,a+11). */                                           \
        s_x[p] = q == 0 ? pack_f16x2(xs[0], xs[2])                                               \
               : q == 1 ? pack_f16x2(xs[8], xs[10])                                              \
               : q == 2 ? pack_f16x2(xs[1], xs[3])                                               \
               : pack_f16x2(xs[9], xs[11]);                                                      \
    }                                                                                            \
    __syncthreads();                                                                             \
    const int row_pair = threadIdx.x >> 3, lane = threadIdx.x & 7;                               \
    const int row0 = blockIdx.x * 32 + row_pair * 2;                                             \
    if (row0 >= n) return;                                                                       \
    const unsigned char* bank = reinterpret_cast<const unsigned char*>(arena) + w_byte_off      \
        + (unsigned long long)(int)arena[id_f32_off + r] * slab_bytes;                           \
    const unsigned char* w0 = bank + (unsigned long long)row0 * ROW_BYTES;                      \
    const unsigned char* w1 = w0 + ROW_BYTES;                                                    \
    float acc0 = 0.0f, acc1 = 0.0f;                                                              \
    _Pragma("unroll")                                                                            \
    for (int it = 0; it < SUBS / 8; ++it) {                                                      \
        const int u = it * 8 + lane, blk = u >> 2, sb = u & 3;                                   \
        const unsigned char* r0 = w0 + blk * 36;                                                 \
        const unsigned char* r1 = w1 + blk * 36;                                                 \
        const unsigned int q00 = *reinterpret_cast<const unsigned int*>(r0 + 4 + 8 * sb);        \
        const unsigned int q01 = *reinterpret_cast<const unsigned int*>(r0 + 8 + 8 * sb);        \
        const unsigned int q10 = *reinterpret_cast<const unsigned int*>(r1 + 4 + 8 * sb);        \
        const unsigned int q11 = *reinterpret_cast<const unsigned int*>(r1 + 8 + 8 * sb);        \
        const unsigned int* xh = s_x + u * 8;                                                    \
        acc0 = fmaf(ue4m3(r0[sb]),                                                               \
                    dot8(q00, xh[0], xh[1], xh[2], xh[3]) + dot8(q01, xh[4], xh[5], xh[6], xh[7]), \
                    acc0);                                                                       \
        acc1 = fmaf(ue4m3(r1[sb]),                                                               \
                    dot8(q10, xh[0], xh[1], xh[2], xh[3]) + dot8(q11, xh[4], xh[5], xh[6], xh[7]), \
                    acc1);                                                                       \
    }                                                                                            \
    _Pragma("unroll")                                                                            \
    for (int off = 4; off > 0; off >>= 1) {                                                      \
        acc0 += __shfl_xor(acc0, off, 8);                                                        \
        acc1 += __shfl_xor(acc1, off, 8);                                                        \
    }                                                                                            \
    if (lane == 0) {                                                                             \
        arena[out_f32_off + (unsigned long long)r * n + row0] = acc0;                            \
        arena[out_f32_off + (unsigned long long)r * n + row0 + 1] = acc1;                        \
    }

extern "C" __global__ void __launch_bounds__(128)
nvfp4_gguf_grouped_gemv_k2304(
    float* __restrict__ arena,
    unsigned long long w_byte_off,
    unsigned long long slab_bytes,
    unsigned long long x_f32_off,
    unsigned long long id_f32_off,
    unsigned long long out_f32_off,
    int n
) {
    NVFP4_GGUF_GROUPED_GEMV(2304)
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_gguf_grouped_gemv_k1152(
    float* __restrict__ arena,
    unsigned long long w_byte_off,
    unsigned long long slab_bytes,
    unsigned long long x_f32_off,
    unsigned long long id_f32_off,
    unsigned long long out_f32_off,
    int n
) {
    NVFP4_GGUF_GROUPED_GEMV(1152)
}
