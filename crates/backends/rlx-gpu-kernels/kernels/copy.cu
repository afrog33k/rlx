// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Flat copy / generic memcpy in arena element units.
extern "C" __global__ void copy(
    float* arena,
    unsigned int n,
    unsigned int in_off,
    unsigned int out_off
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    arena[out_off + i] = arena[in_off + i];
}

// Batched KV scatter across `(slot, token)` pairs in one launch.
// `descs` holds 5 u32s per slot: [src_row, dst_row, cap, kv_heads, flags].
// `flags`: bit 0 = is_swa, bit 1 = token-major (`dst_row + p * kv_heads + h`).
// Grid: (n_slots, n_tokens, 1), block: (256, 1, 1).
extern "C" __global__ void copy_kv_slots(
    float* __restrict__ arena,
    const unsigned int* __restrict__ descs,
    unsigned int n_slots,
    unsigned long long src_base_f32,
    unsigned long long dst_base_f32,
    unsigned int pos,
    unsigned int n_tokens,
    unsigned int row_elems
) {
    unsigned int s = blockIdx.x;
    unsigned int j = blockIdx.y;
    if (s >= n_slots || j >= n_tokens) return;
    unsigned int src_row  = descs[s * 5u + 0u];
    unsigned int dst_row  = descs[s * 5u + 1u];
    unsigned int cap      = descs[s * 5u + 2u];
    unsigned int kv_heads = descs[s * 5u + 3u];
    unsigned int flags    = descs[s * 5u + 4u];
    unsigned int is_swa   = flags & 1u;
    unsigned int tok_maj  = (flags >> 1u) & 1u;
    if (cap == 0u || kv_heads == 0u || row_elems == 0u) return;
    unsigned int p = is_swa ? ((pos + j) % cap) : (pos + j);
    unsigned int total = kv_heads * row_elems;
    for (unsigned int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        unsigned int h = idx / row_elems;
        unsigned int i = idx - h * row_elems;
        unsigned long long srow =
            (unsigned long long)src_row + (unsigned long long)j * kv_heads + h;
        unsigned long long drow = tok_maj
            ? ((unsigned long long)dst_row + (unsigned long long)p * kv_heads + h)
            : ((unsigned long long)dst_row + (unsigned long long)h * cap + p);
        arena[dst_base_f32 + drow * row_elems + i] =
            arena[src_base_f32 + srow * row_elems + i];
    }
}
