//! Quick microbench comparing MlxAffine4_g64 m=8 cold-DRAM kernel variants on Metal:
//!   1. nr1_f32   (current rlx-metal mlx_affine4_g64_mm_f32_sg_tm8: NR0=1, NSG=4)
//!   2. nr2_f32   (NR0=2, NSG=4, 8 cols/TG, x reused 2x)
//!   3. nr4_f32   (NR0=4, NSG=4, 16 cols/TG, x reused 4x)
//!   4. nr4_nsg2  (NR0=4, NSG=2, 8 cols/TG, 64 thr/TG, higher occupancy)
//!   5. nr2_vec4_f32 (NR0=2, NSG=4, uchar4*4 = 16B weight / 32 floats x per lane? No, g=64 is 32B/group!)
//!   6. g64_kloop_f32_nr4 (1 simdgroup row-tile: 8 lanes/group x 4 groups, NR0=4, half x? No, exact f32 first!)
//!   7. nr4_halfx_mma (half x + half dequant? Measures exact error vs f32!)
//!
//! Uses 280 MiB of unique weights (k=2048, n=4096, 56 matrices) so every run is cold DRAM.

use rlx_metal::mtl::{CompileOptions, Device, MTLResourceOptions, MTLSize};
use std::time::Instant;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void raw_uint4_read(
    device const uint4* src [[buffer(0)]],
    device uint4* sink      [[buffer(1)]],
    constant uint& n_vec    [[buffer(2)]],
    uint gid                [[thread_position_in_grid]],
    uint gsz                [[threads_per_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n_vec; i += gsz) {
        acc ^= src[i];
    }
    if (acc.x == 0xDEADBEEFu && acc.y == 0xCAFEBABEu) {
        sink[gid] = acc;
    }
}

// Baseline: exact copy of rlx-metal mlx_affine4_g64_mm_f32_sg_tm8 (NR0=1, NSG=4)
kernel void nr1_f32(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]]
) {
    const uint col0 = tgid.x * 4u + (uint)sgid;
    const uint row0 = tgid.y * 8u;
    if (col0 >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 3u;
    const uint l8 = (uint)slid & 7u;
    device const uchar* w0 = wq + (ulong)col0 * row_bytes + (ulong)l8 * 4ul;
    device const float* sc0_p = scales + (ulong)col0 * n_groups;
    device const float* bi0_p = biases + (ulong)col0 * n_groups;
    device const float* x_base = x + (ulong)row0 * k + (ulong)l8 * 8ul;
    const ulong ks = (ulong)k;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (uint g = g_sub; g < n_groups; g += 4u) {
        const uchar4 qb0 = uchar4(*(device const packed_uchar4*)(w0 + (ulong)g * 32ul));
        const float sc0 = sc0_p[g], bi0 = bi0_p[g];
        const float4 u0a = float4(float(qb0.x&15u),float(qb0.x>>4u),float(qb0.y&15u),float(qb0.y>>4u))*sc0+bi0;
        const float4 u0b = float4(float(qb0.z&15u),float(qb0.z>>4u),float(qb0.w&15u),float(qb0.w>>4u))*sc0+bi0;
        device const float* xb = x_base + (ulong)g * 64ul;
        { const float4 x0=*(device const float4*)(xb), x1=*(device const float4*)(xb+4u); a0+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+ks), x1=*(device const float4*)(xb+ks+4u); a1+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+2ul*ks), x1=*(device const float4*)(xb+2ul*ks+4u); a2+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+3ul*ks), x1=*(device const float4*)(xb+3ul*ks+4u); a3+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+4ul*ks), x1=*(device const float4*)(xb+4ul*ks+4u); a4+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+5ul*ks), x1=*(device const float4*)(xb+5ul*ks+4u); a5+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+6ul*ks), x1=*(device const float4*)(xb+6ul*ks+4u); a6+=dot(u0a,x0)+dot(u0b,x1); }
        { const float4 x0=*(device const float4*)(xb+7ul*ks), x1=*(device const float4*)(xb+7ul*ks+4u); a7+=dot(u0a,x0)+dot(u0b,x1); }
    }
    device float* dbase = out + (ulong)row0 * n;
    { float t=simd_sum(a0); if(slid==0u) dbase[col0]=t; }
    { float t=simd_sum(a1); if(slid==0u) dbase[n+col0]=t; }
    { float t=simd_sum(a2); if(slid==0u) dbase[2ul*n+col0]=t; }
    { float t=simd_sum(a3); if(slid==0u) dbase[3ul*n+col0]=t; }
    { float t=simd_sum(a4); if(slid==0u) dbase[4ul*n+col0]=t; }
    { float t=simd_sum(a5); if(slid==0u) dbase[5ul*n+col0]=t; }
    { float t=simd_sum(a6); if(slid==0u) dbase[6ul*n+col0]=t; }
    { float t=simd_sum(a7); if(slid==0u) dbase[7ul*n+col0]=t; }
}

// NR0=2, NSG=4 (8 cols/TG), x loaded once and reused across 2 cols
kernel void nr2_f32(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]]
) {
    const uint c0 = (tgid.x * 4u + (uint)sgid) * 2u;
    const uint row0 = tgid.y * 8u;
    if (c0 >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 3u;
    const uint l8 = (uint)slid & 7u;
    const ulong woff = (ulong)l8 * 4ul;
    device const uchar* w0 = wq + (ulong)c0 * row_bytes + woff;
    device const uchar* w1 = w0 + row_bytes;
    device const float* sc0 = scales + (ulong)c0 * n_groups;
    device const float* bi0 = biases + (ulong)c0 * n_groups;
    device const float* x_base = x + (ulong)row0 * k + (ulong)l8 * 8ul;
    const ulong ks = (ulong)k;
    float a[2][8];
    for (int c=0;c<2;++c) for (int r=0;r<8;++r) a[c][r] = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 4u) {
        const ulong goff = (ulong)g * 32ul;
        const uchar4 q0 = uchar4(*(device const packed_uchar4*)(w0 + goff));
        const uchar4 q1 = uchar4(*(device const packed_uchar4*)(w1 + goff));
        const float s0 = sc0[g], b0 = bi0[g];
        const float s1 = sc0[n_groups+g], b1 = bi0[n_groups+g];
        const float4 u0a = float4(float(q0.x&15u),float(q0.x>>4u),float(q0.y&15u),float(q0.y>>4u));
        const float4 u0b = float4(float(q0.z&15u),float(q0.z>>4u),float(q0.w&15u),float(q0.w>>4u));
        const float4 u1a = float4(float(q1.x&15u),float(q1.x>>4u),float(q1.y&15u),float(q1.y>>4u));
        const float4 u1b = float4(float(q1.z&15u),float(q1.z>>4u),float(q1.w&15u),float(q1.w>>4u));
        device const float* xb = x_base + (ulong)g * 64ul;
        for (int r=0; r<8; ++r) {
            const float4 x0 = *(device const float4*)(xb + (ulong)r*ks);
            const float4 x1 = *(device const float4*)(xb + (ulong)r*ks + 4u);
            const float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            a[0][r] = fma(s0, dot(u0a,x0)+dot(u0b,x1), fma(b0, sx, a[0][r]));
            a[1][r] = fma(s1, dot(u1a,x0)+dot(u1b,x1), fma(b1, sx, a[1][r]));
        }
    }
    device float* dbase = out + (ulong)row0 * n;
    for (int r=0; r<8; ++r) {
        float t0 = simd_sum(a[0][r]);
        float t1 = simd_sum(a[1][r]);
        if (slid == 0u) {
            dbase[(ulong)r*n + c0] = t0;
            dbase[(ulong)r*n + c0 + 1u] = t1;
        }
    }
}

// NR0=4, x reused 4x across columns, NO repeated dequant mul/add (use bias*sx trick)
kernel void nr4_f32(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]]
) {
    const uint c0 = (tgid.x * 4u + (uint)sgid) * 4u;
    const uint row0 = tgid.y * 8u;
    if (c0 >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 3u;
    const uint l8 = (uint)slid & 7u;
    const ulong woff = (ulong)l8 * 4ul;
    device const uchar* wb = wq + (ulong)c0 * row_bytes + woff;
    device const float* scb = scales + (ulong)c0 * n_groups;
    device const float* bib = biases + (ulong)c0 * n_groups;
    device const float* x_base = x + (ulong)row0 * k + (ulong)l8 * 8ul;
    const ulong ks = (ulong)k;
    float a[4][8];
    for (int c=0;c<4;++c) for (int r=0;r<8;++r) a[c][r] = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 4u) {
        const ulong goff = (ulong)g * 32ul;
        float4 ua[4], ub[4];
        float sc[4], bi[4];
        for (int c=0; c<4; ++c) {
            const uchar4 q = uchar4(*(device const packed_uchar4*)(wb + (ulong)c*row_bytes + goff));
            sc[c] = scb[(ulong)c*n_groups + g];
            bi[c] = bib[(ulong)c*n_groups + g];
            ua[c] = float4(float(q.x&15u),float(q.x>>4u),float(q.y&15u),float(q.y>>4u));
            ub[c] = float4(float(q.z&15u),float(q.z>>4u),float(q.w&15u),float(q.w>>4u));
        }
        device const float* xb = x_base + (ulong)g * 64ul;
        for (int r=0; r<8; ++r) {
            const float4 x0 = *(device const float4*)(xb + (ulong)r*ks);
            const float4 x1 = *(device const float4*)(xb + (ulong)r*ks + 4u);
            const float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            for (int c=0; c<4; ++c) {
                a[c][r] = fma(sc[c], dot(ua[c],x0)+dot(ub[c],x1), fma(bi[c], sx, a[c][r]));
            }
        }
    }
    device float* dbase = out + (ulong)row0 * n;
    for (int r=0; r<8; ++r) {
        for (int c=0; c<4; ++c) {
            float t = simd_sum(a[c][r]);
            if (slid == 0u) dbase[(ulong)r*n + c0 + (uint)c] = t;
        }
    }
}

// NR0=4, NSG=2 (64 thr/TG, 8 cols/TG) - fewer registers/TG
kernel void nr4_nsg2_f32(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]]
) {
    const uint c0 = (tgid.x * 2u + (uint)sgid) * 4u;
    const uint row0 = tgid.y * 8u;
    if (c0 >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 3u;
    const uint l8 = (uint)slid & 7u;
    const ulong woff = (ulong)l8 * 4ul;
    device const uchar* wb = wq + (ulong)c0 * row_bytes + woff;
    device const float* scb = scales + (ulong)c0 * n_groups;
    device const float* bib = biases + (ulong)c0 * n_groups;
    device const float* x_base = x + (ulong)row0 * k + (ulong)l8 * 8ul;
    const ulong ks = (ulong)k;
    float a[4][8];
    for (int c=0;c<4;++c) for (int r=0;r<8;++r) a[c][r] = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 4u) {
        const ulong goff = (ulong)g * 32ul;
        float4 ua[4], ub[4];
        float sc[4], bi[4];
        for (int c=0; c<4; ++c) {
            const uchar4 q = uchar4(*(device const packed_uchar4*)(wb + (ulong)c*row_bytes + goff));
            sc[c] = scb[(ulong)c*n_groups + g];
            bi[c] = bib[(ulong)c*n_groups + g];
            ua[c] = float4(float(q.x&15u),float(q.x>>4u),float(q.y&15u),float(q.y>>4u));
            ub[c] = float4(float(q.z&15u),float(q.z>>4u),float(q.w&15u),float(q.w>>4u));
        }
        device const float* xb = x_base + (ulong)g * 64ul;
        for (int r=0; r<8; ++r) {
            const float4 x0 = *(device const float4*)(xb + (ulong)r*ks);
            const float4 x1 = *(device const float4*)(xb + (ulong)r*ks + 4u);
            const float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            for (int c=0; c<4; ++c) {
                a[c][r] = fma(sc[c], dot(ua[c],x0)+dot(ub[c],x1), fma(bi[c], sx, a[c][r]));
            }
        }
    }
    device float* dbase = out + (ulong)row0 * n;
    for (int r=0; r<8; ++r) {
        for (int c=0; c<4; ++c) {
            float t = simd_sum(a[c][r]);
            if (slid == 0u) dbase[(ulong)r*n + c0 + (uint)c] = t;
        }
    }
}

// 16-byte coalesced weight load variant (1 thread = 1 full 32B? No: 2 lanes/group, 16 groups/iter = 512B/sg!)
// Simdgroup NR0=4 using uint4 (16B = 32 weights!) + HALF x in threadgroup/cache!
// Exact f32 accumulators, f32 x loaded ONCE into registers per k-step and cast to half4.
kernel void nr4_u4_f32acc(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]]
) {
    // 2 lanes per 64-elem (32-byte) group -> 16 groups/iter = 512B coalesced per column!
    const uint c0 = (tgid.x * 4u + (uint)sgid) * 4u;
    const uint row0 = tgid.y * 8u;
    if (c0 >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 1u;
    const uint half_g = (uint)slid & 1u;
    const ulong woff = (ulong)half_g * 16ul;
    device const uchar* wb = wq + (ulong)c0 * row_bytes + woff;
    device const float* scb = scales + (ulong)c0 * n_groups;
    device const float* bib = biases + (ulong)c0 * n_groups;
    device const float* x_base = x + (ulong)row0 * k + (ulong)half_g * 32ul;
    const ulong ks = (ulong)k;
    float a[4][8];
    for (int c=0;c<4;++c) for (int r=0;r<8;++r) a[c][r] = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 16u) {
        const ulong goff = (ulong)g * 32ul;
        uint4 qv[4];
        float sc[4], bi[4];
        for (int c=0; c<4; ++c) {
            qv[c] = *(device const uint4*)(wb + (ulong)c*row_bytes + goff);
            sc[c] = scb[(ulong)c*n_groups + g];
            bi[c] = bib[(ulong)c*n_groups + g];
        }
        device const float* xb = x_base + (ulong)g * 64ul;
        for (int r=0; r<8; ++r) {
            device const float* xr = xb + (ulong)r * ks;
            // Load 32 floats = 8 float4
            float4 xv[8];
            float sx = 0.0f;
            for (int i=0; i<8; ++i) {
                xv[i] = *(device const float4*)(xr + i*4);
                sx += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
            }
            for (int c=0; c<4; ++c) {
                float d = 0.0f;
                const uint words[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
                for (int w=0; w<4; ++w) {
                    const uint q = words[w];
                    const float4 u0 = float4(float(q&0xFu), float((q>>4)&0xFu), float((q>>8)&0xFu), float((q>>12)&0xFu));
                    const float4 u1 = float4(float((q>>16)&0xFu), float((q>>20)&0xFu), float((q>>24)&0xFu), float((q>>28)&0xFu));
                    d += dot(u0, xv[w*2]) + dot(u1, xv[w*2+1]);
                }
                a[c][r] = fma(sc[c], d, fma(bi[c], sx, a[c][r]));
            }
        }
    }
    device float* dbase = out + (ulong)row0 * n;
    for (int r=0; r<8; ++r) {
        for (int c=0; c<4; ++c) {
            float t = simd_sum(a[c][r]);
            if (slid == 0u) dbase[(ulong)r*n + c0 + (uint)c] = t;
        }
    }
}

// Simdgroup-matrix 8x8 m=8! Each simdgroup owns 8 rows x 8 cols (1 uint4=32 weights? No: 1 simdgroup reads W into SMEM half8x32 and X into SMEM half8x32 -> mma!)
// Actually: grid=(ceil(n/32), ceil(m/8)), 4 simdgroups = 128 thr/TG, each TG computes 8x32 tile (4 sg * 8 cols).
kernel void qmm_sgm_8x32(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort slid                [[thread_index_in_simdgroup]],
    ushort tid                 [[thread_index_in_threadgroup]]
) {
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 32u;
    const uint col_sg = col_tg + (uint)sgid * 8u;
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 64];     // 1 KiB
    threadgroup half sh_w[32 * 64];    // 4 KiB
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < n_groups; ++g) {
        // Load X [8 x 64] collaboratively (128 threads -> 4 elems each)
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            uint r = idx / 64u, c = idx & 63u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + (ulong)g * 64ul + c]);
        }
        // Load & dequant W [32 cols x 64 k] collaboratively (128 threads -> 1 col/4 thr = 16 k/thr = 8 bytes/thr)
        {
            uint col_l = tid >> 2u;   // 0..31
            uint seg = tid & 3u;      // 0..3 (8 bytes = 16 weights)
            uint col = col_tg + col_l;
            uint2 pk = *(device const uint2*)(wq + (ulong)col * row_bytes + (ulong)g * 32ul + (ulong)seg * 8ul);
            half sc = half(scales[(ulong)col * n_groups + g]);
            half bi = half(biases[(ulong)col * n_groups + g]);
            uint dst = col_l * 64u + seg * 16u;
            uint w0 = pk.x, w1 = pk.y;
            for (uint i = 0; i < 8; ++i) {
                sh_w[dst + i]      = fma(half((w0 >> (i*4u)) & 0xFu), sc, bi);
                sh_w[dst + 8u + i] = fma(half((w1 >> (i*4u)) & 0xFu), sc, bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup multiplies X[8x64] * W[8x64]^T in 8 chunks of 8x8.
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax;
            simdgroup_matrix<half, 8, 8> bw;
            simdgroup_load(ax, sh_x + kk, 64);
            simdgroup_load(bw, sh_w + ((uint)sgid * 8u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bw, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out + (ulong)row0 * n + col_sg, n);
}

// Simdgroup-matrix 8x64 (2x wider W tile per X load, 8 simdgroups = 256 thr/TG)!
kernel void qmm_sgm_8x64(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]]
) {
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 64u;
    const uint col_sg = col_tg + (uint)sgid * 8u;
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 64];     // 1 KiB
    threadgroup half sh_w[64 * 64];    // 8 KiB
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < n_groups; ++g) {
        for (uint idx = tid; idx < 8u * 64u; idx += 256u) {
            uint r = idx / 64u, c = idx & 63u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + (ulong)g * 64ul + c]);
        }
        {
            uint col_l = tid >> 2u;   // 0..63
            uint seg = tid & 3u;      // 0..3 (8 bytes = 16 weights)
            uint col = col_tg + col_l;
            uint2 pk = *(device const uint2*)(wq + (ulong)col * row_bytes + (ulong)g * 32ul + (ulong)seg * 8ul);
            half sc = half(scales[(ulong)col * n_groups + g]);
            half bi = half(biases[(ulong)col * n_groups + g]);
            uint dst = col_l * 64u + seg * 16u;
            uint w0 = pk.x, w1 = pk.y;
            for (uint i = 0; i < 8; ++i) {
                sh_w[dst + i]      = fma(half((w0 >> (i*4u)) & 0xFu), sc, bi);
                sh_w[dst + 8u + i] = fma(half((w1 >> (i*4u)) & 0xFu), sc, bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax;
            simdgroup_matrix<half, 8, 8> bw;
            simdgroup_load(ax, sh_x + kk, 64);
            simdgroup_load(bw, sh_w + ((uint)sgid * 8u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bw, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out + (ulong)row0 * n + col_sg, n);
}

// NO-SMEM-FOR-W variant: register dequant + NR0=4 using half4? No, compare NR0=8 f32 first!
// And try NR0=2 with NO inner loop (unrolled 8 rows) + half X pre-cast?
kernel void qmm_sgm_8x64_no_x_reload(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort sgid                [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]]
) {
    // 4 simdgroups (128 thr), each simdgroup computes 2 tiles of 8 cols = 16 cols -> 64 cols/TG!
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 64u;
    const uint col_sg = col_tg + (uint)sgid * 16u;
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 64];     // 1 KiB
    threadgroup half sh_w[64 * 64];    // 8 KiB
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < n_groups; ++g) {
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            uint r = idx / 64u, c = idx & 63u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + (ulong)g * 64ul + c]);
        }
        // 128 threads load 64 cols x 32 bytes = 2048B -> 16B (uint4) per thread!
        {
            uint col_l = tid >> 1u;   // 0..63
            uint seg = tid & 1u;      // 0..1 (16 bytes = 32 weights)
            uint col = col_tg + col_l;
            uint4 pk = *(device const uint4*)(wq + (ulong)col * row_bytes + (ulong)g * 32ul + (ulong)seg * 16ul);
            half sc = half(scales[(ulong)col * n_groups + g]);
            half bi = half(biases[(ulong)col * n_groups + g]);
            uint dst = col_l * 64u + seg * 32u;
            const uint ws[4] = {pk.x, pk.y, pk.z, pk.w};
            for (uint j = 0; j < 4; ++j) {
                uint w = ws[j];
                for (uint i = 0; i < 8; ++i) {
                    sh_w[dst + j*8u + i] = fma(half((w >> (i*4u)) & 0xFu), sc, bi);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax, bw0, bw1;
            simdgroup_load(ax, sh_x + kk, 64);
            simdgroup_load(bw0, sh_w + ((uint)sgid * 16u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_load(bw1, sh_w + ((uint)sgid * 16u + 8u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ax, bw0, acc0);
            simdgroup_multiply_accumulate(acc1, ax, bw1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, out + (ulong)row0 * n + col_sg, n);
    simdgroup_store(acc1, out + (ulong)row0 * n + col_sg + 8u, n);
}

// ── Half-scale/bias (4.5 MiB/matrix instead of 5.0 MiB) m=8 & m=1 variants ──

// 1) 16 cols/TG (256 TGs for n=4096), 2 simdgroups = 64 thr/TG.
kernel void qmm_sgm_8x16_halfsb(
    device const float* x     [[buffer(0)]],
    device const uchar* wq    [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant uint& m          [[buffer(5)]],
    constant uint& k          [[buffer(6)]],
    constant uint& n          [[buffer(7)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    ushort sgid               [[simdgroup_index_in_threadgroup]],
    ushort tid                [[thread_index_in_threadgroup]]
) {
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 16u;
    const uint col_sg = col_tg + (uint)sgid * 8u;
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 64];
    threadgroup half sh_w[16 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < n_groups; ++g) {
        for (uint idx = tid; idx < 8u * 64u; idx += 64u) {
            uint r = idx / 64u, c = idx & 63u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + (ulong)g * 64ul + c]);
        }
        // 64 threads load 16 cols x 32B = 512B -> 8B (uint2 = 16 weights) per thread.
        {
            uint col_l = tid >> 2u;
            uint seg = tid & 3u;
            uint col = col_tg + col_l;
            uint2 pk = *(device const uint2*)(wq + (ulong)col * row_bytes + (ulong)g * 32ul + (ulong)seg * 8ul);
            half sc = scales[(ulong)col * n_groups + g];
            half bi = biases[(ulong)col * n_groups + g];
            uint dst = col_l * 64u + seg * 16u;
            uint w0 = pk.x, w1 = pk.y;
            for (uint i = 0; i < 8; ++i) {
                sh_w[dst + i]      = fma(half((w0 >> (i*4u)) & 0xFu), sc, bi);
                sh_w[dst + 8u + i] = fma(half((w1 >> (i*4u)) & 0xFu), sc, bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax;
            simdgroup_matrix<half, 8, 8> bw;
            simdgroup_load(ax, sh_x + kk, 64);
            simdgroup_load(bw, sh_w + ((uint)sgid * 8u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bw, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out + (ulong)row0 * n + col_sg, n);
}

// 2) 32 cols/TG (128 TGs), 4 simdgroups = 128 thr/TG, k=128 (2 groups) per iteration (halves barriers).
kernel void qmm_sgm_8x32_k128_halfsb(
    device const float* x     [[buffer(0)]],
    device const uchar* wq    [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant uint& m          [[buffer(5)]],
    constant uint& k          [[buffer(6)]],
    constant uint& n          [[buffer(7)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    ushort sgid               [[simdgroup_index_in_threadgroup]],
    ushort tid                [[thread_index_in_threadgroup]]
) {
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 32u;
    const uint col_sg = col_tg + (uint)sgid * 8u;
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 128];   // 2 KiB
    threadgroup half sh_w[32 * 128];  // 8 KiB
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < n_groups; g += 2u) {
        const ulong kbase = (ulong)g * 64ul;
        for (uint idx = tid; idx < 8u * 128u; idx += 128u) {
            uint r = idx / 128u, c = idx & 127u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + kbase + c]);
        }
        // 128 threads load 32 cols x 2 groups x 32B = 2048B -> 16B (uint4) per thread (2 groups per col = 4 thr/col).
        {
            uint col_l = tid >> 2u;   // 0..31
            uint seg = tid & 3u;      // 0..3 -> 16B each covering k=0..127
            uint col = col_tg + col_l;
            uint g_off = seg >> 1u;   // 0 or 1
            uint half_g = seg & 1u;   // 0 or 1 (16B)
            uint gg = g + g_off;
            uint4 pk = *(device const uint4*)(wq + (ulong)col * row_bytes + (ulong)gg * 32ul + (ulong)half_g * 16ul);
            half sc = scales[(ulong)col * n_groups + gg];
            half bi = biases[(ulong)col * n_groups + gg];
            uint dst = col_l * 128u + seg * 32u;
            const uint ws[4] = {pk.x, pk.y, pk.z, pk.w};
            for (uint j = 0; j < 4; ++j) {
                uint w = ws[j];
                for (uint i = 0; i < 8; ++i) {
                    sh_w[dst + j * 8u + i] = fma(half((w >> (i * 4u)) & 0xFu), sc, bi);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 128u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax;
            simdgroup_matrix<half, 8, 8> bw;
            simdgroup_load(ax, sh_x + kk, 128);
            simdgroup_load(bw, sh_w + ((uint)sgid * 8u) * 128u + kk, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bw, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out + (ulong)row0 * n + col_sg, n);
}

// 3) 32 cols/TG x split_k=4 (512 TGs total for n=4096), saturates M4 Max 40 / M2 Ultra 76 cores.
kernel void qmm_sgm_8x32_sk4_halfsb(
    device const float* x     [[buffer(0)]],
    device const uchar* wq    [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device float* partial     [[buffer(4)]],
    constant uint& m          [[buffer(5)]],
    constant uint& k          [[buffer(6)]],
    constant uint& n          [[buffer(7)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    ushort sgid               [[simdgroup_index_in_threadgroup]],
    ushort tid                [[thread_index_in_threadgroup]]
) {
    const uint row0 = tgid.y * 8u;
    const uint col_tg = tgid.x * 32u;
    const uint col_sg = col_tg + (uint)sgid * 8u;
    const uint sk = tgid.z; // 0..3
    if (col_tg >= n || row0 >= m) return;
    const uint n_groups = k / 64u;
    const uint g_chunk = n_groups / 4u;
    const uint g_start = sk * g_chunk;
    const uint g_end = (sk == 3u) ? n_groups : (g_start + g_chunk);
    const ulong row_bytes = (ulong)n_groups * 32ul;

    threadgroup half sh_x[8 * 64];
    threadgroup half sh_w[32 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = g_start; g < g_end; ++g) {
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            uint r = idx / 64u, c = idx & 63u;
            sh_x[idx] = half(x[(ulong)(row0 + r) * k + (ulong)g * 64ul + c]);
        }
        {
            uint col_l = tid >> 2u;
            uint seg = tid & 3u;
            uint col = col_tg + col_l;
            uint2 pk = *(device const uint2*)(wq + (ulong)col * row_bytes + (ulong)g * 32ul + (ulong)seg * 8ul);
            half sc = scales[(ulong)col * n_groups + g];
            half bi = biases[(ulong)col * n_groups + g];
            uint dst = col_l * 64u + seg * 16u;
            uint w0 = pk.x, w1 = pk.y;
            for (uint i = 0; i < 8; ++i) {
                sh_w[dst + i]      = fma(half((w0 >> (i*4u)) & 0xFu), sc, bi);
                sh_w[dst + 8u + i] = fma(half((w1 >> (i*4u)) & 0xFu), sc, bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ax;
            simdgroup_matrix<half, 8, 8> bw;
            simdgroup_load(ax, sh_x + kk, 64);
            simdgroup_load(bw, sh_w + ((uint)sgid * 8u) * 64u + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bw, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, partial + ((ulong)sk * m + row0) * n + col_sg, n);
}

kernel void reduce_splitk_f32(
    device const float* partial [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant uint& count        [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = partial[gid] + partial[gid + count] + partial[gid + 2u * count] + partial[gid + 3u * count];
}

// 4) m=1 GEMV with uint4 (16B) coalesced weight loads + half scales/biases (2 lanes/group, 16 groups/iter = 512B/sg, NR0=2).
kernel void mv_m1_u4_halfsb(
    device const float* x     [[buffer(0)]],
    device const uchar* wq    [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant uint& m          [[buffer(5)]],
    constant uint& k          [[buffer(6)]],
    constant uint& n          [[buffer(7)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    ushort sgid               [[simdgroup_index_in_threadgroup]],
    ushort slid               [[thread_index_in_simdgroup]]
) {
    (void)m;
    const uint col0 = (tgid.x * 4u + (uint)sgid) * 2u;
    if (col0 >= n || k == 0u) return;
    const bool has1 = (col0 + 1u) < n;
    const uint col1 = has1 ? (col0 + 1u) : col0;
    const uint n_groups = k / 64u;
    const ulong row_bytes = (ulong)n_groups * 32ul;
    const uint g_sub = (uint)slid >> 1u;     // 0..15
    const uint half_g = (uint)slid & 1u;     // 0 or 1 (16B = 32 weights)
    const ulong woff = (ulong)half_g * 16ul;
    device const uchar* w0 = wq + (ulong)col0 * row_bytes + woff;
    device const uchar* w1 = wq + (ulong)col1 * row_bytes + woff;
    device const half* sc0_p = scales + (ulong)col0 * n_groups;
    device const half* bi0_p = biases + (ulong)col0 * n_groups;
    device const half* sc1_p = scales + (ulong)col1 * n_groups;
    device const half* bi1_p = biases + (ulong)col1 * n_groups;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 16u) {
        const ulong goff = (ulong)g * 32ul;
        const uint4 pk0 = *(device const uint4*)(w0 + goff);
        const uint4 pk1 = has1 ? *(device const uint4*)(w1 + goff) : uint4(0);
        const float sc0 = float(sc0_p[g]), bi0 = float(bi0_p[g]);
        const float sc1 = has1 ? float(sc1_p[g]) : 0.0f, bi1 = has1 ? float(bi1_p[g]) : 0.0f;
        device const float* xr = x + (ulong)g * 64ul + (ulong)half_g * 32ul;
        const uint ws0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
        const uint ws1[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
        float d0 = 0.0f, d1 = 0.0f, sx = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float4 x0 = *(device const float4*)(xr + w * 8);
            const float4 x1 = *(device const float4*)(xr + w * 8 + 4);
            sx += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            const uint q0 = ws0[w];
            const float4 u0a = float4(float(q0 & 0xFu), float((q0 >> 4) & 0xFu), float((q0 >> 8) & 0xFu), float((q0 >> 12) & 0xFu));
            const float4 u0b = float4(float((q0 >> 16) & 0xFu), float((q0 >> 20) & 0xFu), float((q0 >> 24) & 0xFu), float((q0 >> 28) & 0xFu));
            d0 += dot(u0a, x0) + dot(u0b, x1);
            if (has1) {
                const uint q1 = ws1[w];
                const float4 u1a = float4(float(q1 & 0xFu), float((q1 >> 4) & 0xFu), float((q1 >> 8) & 0xFu), float((q1 >> 12) & 0xFu));
                const float4 u1b = float4(float((q1 >> 16) & 0xFu), float((q1 >> 20) & 0xFu), float((q1 >> 24) & 0xFu), float((q1 >> 28) & 0xFu));
                d1 += dot(u1a, x0) + dot(u1b, x1);
            }
        }
        a0 = fma(sc0, d0, fma(bi0, sx, a0));
        if (has1) a1 = fma(sc1, d1, fma(bi1, sx, a1));
    }
    const float t0 = simd_sum(a0);
    if (slid == 0u) out[col0] = t0;
    if (has1) {
        const float t1 = simd_sum(a1);
        if (slid == 0u) out[col1] = t1;
    }
}
"#;

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    sign | ((new_exp as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fe = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | fe | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let fe = ((exp as i32 - 15 + 127) as u32) << 23;
    f32::from_bits(sign | fe | (mant << 13))
}

fn f16_bytes(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    let mut round = Vec::with_capacity(v.len());
    for &x in v {
        let bits = f32_to_f16_bits(x);
        bytes.extend_from_slice(&bits.to_le_bytes());
        round.push(f16_bits_to_f32(bits));
    }
    (bytes, round)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn cpu_ref(x: &[f32], wq: &[u8], sc: &[f32], bi: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let ng = k / 64;
    let rb = ng * 32;
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0f32;
            for g in 0..ng {
                let scale = sc[c * ng + g];
                let bias = bi[c * ng + g];
                for i in 0..32 {
                    let b = wq[c * rb + g * 32 + i];
                    let w0 = (b & 0xF) as f32 * scale + bias;
                    let w1 = (b >> 4) as f32 * scale + bias;
                    s += x[r * k + g * 64 + i * 2] * w0 + x[r * k + g * 64 + i * 2 + 1] * w1;
                }
            }
            out[r * n + c] = s;
        }
    }
    out
}

fn err_stats(got: &[f32], refv: &[f32]) -> (f32, f64) {
    let mut max_e = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(refv.iter()) {
        max_e = max_e.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    (max_e, dot / (na.sqrt() * nb.sqrt()).max(1e-30))
}

fn main() {
    let dev = Device::system_default().expect("no Metal device");
    let queue = dev.new_command_queue();
    let opts = CompileOptions::new();
    let lib = dev.new_library_with_source(MSL, &opts).expect("MSL compile failed");
    let mk = |name: &str| {
        let f = lib.get_function(name, None).expect(name);
        dev.new_compute_pipeline_state_with_function(&f).expect(name)
    };

    // Raw ceiling 512 MiB
    let raw_bytes = 512usize * 1024 * 1024;
    let raw_buf = dev.new_buffer(raw_bytes as u64, MTLResourceOptions::StorageModeShared);
    let sink_buf = dev.new_buffer(4096 * 16, MTLResourceOptions::StorageModeShared);
    let p_raw = mk("raw_uint4_read");
    let n_vec = (raw_bytes / 16) as u32;
    let raw_gbps = {
        let mut ts = Vec::new();
        for it in 0..7 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&p_raw);
            enc.set_buffer(0, Some(&raw_buf), 0);
            enc.set_buffer(1, Some(&sink_buf), 0);
            enc.set_bytes(2, 4, &n_vec as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(2048, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if it >= 2 { ts.push(t0.elapsed().as_secs_f64()); }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (raw_bytes as f64) / ts[ts.len() / 2] / 1e9
    };
    println!("device={} raw_uint4_cold_dram_gb_s={:.1}", dev.name(), raw_gbps);

    let (m, k, n): (usize, usize, usize) = (8, 2048, 4096);
    let ng = k / 64;
    let w_one = n * ng * 32; // 4 MiB
    let sc_one = n * ng * 4; // 0.5 MiB
    let bi_one = n * ng * 4; // 0.5 MiB
    let bytes_per_op = w_one + sc_one + bi_one; // 5 MiB
    let n_unique = 56usize; // 280 MiB cold DRAM

    let mut wq = vec![0u8; w_one];
    for (i, b) in wq.iter_mut().enumerate() { *b = ((i * 73 + 19) & 0xFF) as u8; }
    let sc: Vec<f32> = (0..(n * ng)).map(|i| 0.01 + ((i * 17) % 31) as f32 * 0.001).collect();
    let bi: Vec<f32> = (0..(n * ng)).map(|i| -0.05 + ((i * 13) % 19) as f32 * 0.005).collect();
    let x: Vec<f32> = (0..(m * k)).map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) * 0.01).collect();
    let ref_out = cpu_ref(&x, &wq, &sc, &bi, m, k, n);

    let x_buf = dev.new_buffer_with_data(f32_bytes(&x).as_ptr() as *const _, (m * k * 4) as u64, MTLResourceOptions::StorageModeShared);
    let sc_b = f32_bytes(&sc);
    let bi_b = f32_bytes(&bi);
    let w_all = dev.new_buffer((w_one * n_unique) as u64, MTLResourceOptions::StorageModeShared);
    let sc_all = dev.new_buffer((sc_one * n_unique) as u64, MTLResourceOptions::StorageModeShared);
    let bi_all = dev.new_buffer((bi_one * n_unique) as u64, MTLResourceOptions::StorageModeShared);
    let out_buf = dev.new_buffer((m * n * 4) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        let wp = w_all.contents() as *mut u8;
        let sp = sc_all.contents() as *mut u8;
        let bp = bi_all.contents() as *mut u8;
        for r in 0..n_unique {
            std::ptr::copy_nonoverlapping(wq.as_ptr(), wp.add(r * w_one), w_one);
            std::ptr::copy_nonoverlapping(sc_b.as_ptr(), sp.add(r * sc_one), sc_one);
            std::ptr::copy_nonoverlapping(bi_b.as_ptr(), bp.add(r * bi_one), bi_one);
        }
    }

    let variants: &[(&str, u64, u64)] = &[
        ("nr1_f32", 4, 128),
        ("nr2_f32", 8, 128),
        ("nr4_f32", 16, 128),
        ("nr4_nsg2_f32", 8, 64),
        ("nr4_u4_f32acc", 16, 128),
        ("qmm_sgm_8x32", 32, 128),
        ("qmm_sgm_8x64", 64, 256),
        ("qmm_sgm_8x64_no_x_reload", 64, 128),
    ];
    let (mu, ku, nu) = (m as u32, k as u32, n as u32);
    for &(name, cols_per_tg, thr_per_tg) in variants {
        let pipe = mk(name);
        let grid = MTLSize::new((n as u64).div_ceil(cols_per_tg), 1, 1);
        let tg = MTLSize::new(thr_per_tg, 1, 1);
        let mut ts = Vec::new();
        for it in 0..10 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_buffer(0, Some(&x_buf), 0);
            enc.set_buffer(4, Some(&out_buf), 0);
            enc.set_bytes(5, 4, &mu as *const u32 as *const _);
            enc.set_bytes(6, 4, &ku as *const u32 as *const _);
            enc.set_bytes(7, 4, &nu as *const u32 as *const _);
            for r in 0..n_unique {
                enc.set_buffer(1, Some(&w_all), (r * w_one) as u64);
                enc.set_buffer(2, Some(&sc_all), (r * sc_one) as u64);
                enc.set_buffer(3, Some(&bi_all), (r * bi_one) as u64);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 { ts.push(t0.elapsed().as_secs_f64()); }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_s = ts[ts.len() / 2];
        let op_ms = med_s * 1e3 / (n_unique as f64);
        let gbps = (bytes_per_op as f64 * n_unique as f64) / med_s / 1e9;
        let pct = 100.0 * gbps / raw_gbps;
        let got = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, m * n) };
        let (max_e, cos) = err_stats(got, &ref_out);
        println!(
            "{name:26} op_ms={op_ms:.4}  gb_s={gbps:6.1} ({pct:4.1}% raw)  max_err={max_e:.2e}  cos={cos:.8}"
        );
    }

    // ── Half-scale/bias (4.5 MiB/matrix) m=8 & m=1 follow-up ──
    let (sc_h_b, sc_h_f) = f16_bytes(&sc);
    let (bi_h_b, bi_h_f) = f16_bytes(&bi);
    let sc_h_one = sc_h_b.len(); // 0.25 MiB
    let bi_h_one = bi_h_b.len(); // 0.25 MiB
    let bytes_h_op = w_one + sc_h_one + bi_h_one; // 4.5 MiB
    let ref_out_h = cpu_ref(&x, &wq, &sc_h_f, &bi_h_f, m, k, n);

    let sc_h_all = dev.new_buffer((sc_h_one * n_unique) as u64, MTLResourceOptions::StorageModeShared);
    let bi_h_all = dev.new_buffer((bi_h_one * n_unique) as u64, MTLResourceOptions::StorageModeShared);
    let partial_buf = dev.new_buffer((4 * m * n * 4) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        let sp = sc_h_all.contents() as *mut u8;
        let bp = bi_h_all.contents() as *mut u8;
        for r in 0..n_unique {
            std::ptr::copy_nonoverlapping(sc_h_b.as_ptr(), sp.add(r * sc_h_one), sc_h_one);
            std::ptr::copy_nonoverlapping(bi_h_b.as_ptr(), bp.add(r * bi_h_one), bi_h_one);
        }
    }

    println!("--- half scales/biases (4.5 MiB/matrix, n_unique={n_unique}, footprint={:.1} MiB) ---", (bytes_h_op * n_unique) as f64 / (1024.0 * 1024.0));
    let half_variants: &[(&str, u64, u64)] = &[
        ("qmm_sgm_8x16_halfsb", 16, 64),
        ("qmm_sgm_8x32_k128_halfsb", 32, 128),
    ];
    for &(name, cols_per_tg, thr_per_tg) in half_variants {
        let pipe = mk(name);
        let grid = MTLSize::new((n as u64).div_ceil(cols_per_tg), 1, 1);
        let tg = MTLSize::new(thr_per_tg, 1, 1);
        let mut ts = Vec::new();
        for it in 0..10 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_buffer(0, Some(&x_buf), 0);
            enc.set_buffer(4, Some(&out_buf), 0);
            enc.set_bytes(5, 4, &mu as *const u32 as *const _);
            enc.set_bytes(6, 4, &ku as *const u32 as *const _);
            enc.set_bytes(7, 4, &nu as *const u32 as *const _);
            for r in 0..n_unique {
                enc.set_buffer(1, Some(&w_all), (r * w_one) as u64);
                enc.set_buffer(2, Some(&sc_h_all), (r * sc_h_one) as u64);
                enc.set_buffer(3, Some(&bi_h_all), (r * bi_h_one) as u64);
                enc.dispatch_thread_groups(grid, tg);
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 { ts.push(t0.elapsed().as_secs_f64()); }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_s = ts[ts.len() / 2];
        let op_ms = med_s * 1e3 / (n_unique as f64);
        let gbps = (bytes_h_op as f64 * n_unique as f64) / med_s / 1e9;
        let pct = 100.0 * gbps / raw_gbps;
        let got = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, m * n) };
        let (max_e, cos) = err_stats(got, &ref_out_h);
        println!(
            "{name:26} op_ms={op_ms:.4}  gb_s={gbps:6.1} ({pct:4.1}% raw)  max_err={max_e:.2e}  cos={cos:.8}"
        );
    }

    // Split-K=4 + reduction timed inside the same command buffer.
    {
        let p_sk = mk("qmm_sgm_8x32_sk4_halfsb");
        let p_red = mk("reduce_splitk_f32");
        let grid_sk = MTLSize::new((n as u64).div_ceil(32), 1, 4);
        let tg_sk = MTLSize::new(128, 1, 1);
        let count_u = (m * n) as u32;
        let grid_red = MTLSize::new((count_u as u64).div_ceil(256), 1, 1);
        let tg_red = MTLSize::new(256, 1, 1);
        let mut ts = Vec::new();
        for it in 0..10 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for r in 0..n_unique {
                enc.set_compute_pipeline_state(&p_sk);
                enc.set_buffer(0, Some(&x_buf), 0);
                enc.set_buffer(1, Some(&w_all), (r * w_one) as u64);
                enc.set_buffer(2, Some(&sc_h_all), (r * sc_h_one) as u64);
                enc.set_buffer(3, Some(&bi_h_all), (r * bi_h_one) as u64);
                enc.set_buffer(4, Some(&partial_buf), 0);
                enc.set_bytes(5, 4, &mu as *const u32 as *const _);
                enc.set_bytes(6, 4, &ku as *const u32 as *const _);
                enc.set_bytes(7, 4, &nu as *const u32 as *const _);
                enc.dispatch_thread_groups(grid_sk, tg_sk);

                enc.set_compute_pipeline_state(&p_red);
                enc.set_buffer(0, Some(&partial_buf), 0);
                enc.set_buffer(1, Some(&out_buf), 0);
                enc.set_bytes(2, 4, &count_u as *const u32 as *const _);
                enc.dispatch_thread_groups(grid_red, tg_red);
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 { ts.push(t0.elapsed().as_secs_f64()); }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_s = ts[ts.len() / 2];
        let op_ms = med_s * 1e3 / (n_unique as f64);
        let gbps = (bytes_h_op as f64 * n_unique as f64) / med_s / 1e9;
        let pct = 100.0 * gbps / raw_gbps;
        let got = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, m * n) };
        let (max_e, cos) = err_stats(got, &ref_out_h);
        println!(
            "{:26} op_ms={op_ms:.4}  gb_s={gbps:6.1} ({pct:4.1}% raw)  max_err={max_e:.2e}  cos={cos:.8}",
            "qmm_sgm_8x32_sk4_halfsb"
        );
    }

    // m=1 GEMV with uint4 + half scales/biases.
    {
        let p_mv = mk("mv_m1_u4_halfsb");
        let grid_mv = MTLSize::new((n as u64).div_ceil(8), 1, 1);
        let tg_mv = MTLSize::new(128, 1, 1);
        let m1_u = 1u32;
        let x1_buf = dev.new_buffer_with_data(f32_bytes(&x[..k]).as_ptr() as *const _, (k * 4) as u64, MTLResourceOptions::StorageModeShared);
        let out1_buf = dev.new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared);
        let mut ts = Vec::new();
        for it in 0..10 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&p_mv);
            enc.set_buffer(0, Some(&x1_buf), 0);
            enc.set_buffer(4, Some(&out1_buf), 0);
            enc.set_bytes(5, 4, &m1_u as *const u32 as *const _);
            enc.set_bytes(6, 4, &ku as *const u32 as *const _);
            enc.set_bytes(7, 4, &nu as *const u32 as *const _);
            for r in 0..n_unique {
                enc.set_buffer(1, Some(&w_all), (r * w_one) as u64);
                enc.set_buffer(2, Some(&sc_h_all), (r * sc_h_one) as u64);
                enc.set_buffer(3, Some(&bi_h_all), (r * bi_h_one) as u64);
                enc.dispatch_thread_groups(grid_mv, tg_mv);
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 { ts.push(t0.elapsed().as_secs_f64()); }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_s = ts[ts.len() / 2];
        let op_ms = med_s * 1e3 / (n_unique as f64);
        let gbps = (bytes_h_op as f64 * n_unique as f64) / med_s / 1e9;
        let pct = 100.0 * gbps / raw_gbps;
        let got1 = unsafe { std::slice::from_raw_parts(out1_buf.contents() as *const f32, n) };
        let ref1 = cpu_ref(&x[..k], &wq, &sc_h_f, &bi_h_f, 1, k, n);
        let (max_e, cos) = err_stats(got1, &ref1);
        println!(
            "{:26} op_ms={op_ms:.4}  gb_s={gbps:6.1} ({pct:4.1}% raw)  max_err={max_e:.2e}  cos={cos:.8}  (m=1)",
            "mv_m1_u4_halfsb"
        );
    }
}
