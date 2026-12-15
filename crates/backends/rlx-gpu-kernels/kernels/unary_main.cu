// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Element-wise unary/activation + cast on the f32-uniform arena.
//
// The activation dispatch `rlx_activation_apply(op, x)` (op 0..28) is @generated
// from the shared rlxsl manifest and prepended to this file at build time (see
// build.rs). The math is defined ONCE in `rlxsl::activation_expr` and shared
// with the other backends' emitters; op ids follow
// `rlx_ir::opcodes::Activation::opcode_relu_first`. `erf` lowers to the native
// hardware `erff` here.
//
// Cast selectors stay here (they are `Op::Cast` on the f32-uniform arena — the
// dst dtype's *value* is written back as f32). Keep in sync with `classify_cast`
// in the CUDA/ROCm backends and unary.comp / unary.cl:
//   100=f32->i8  101=f32->i16 102=f32->i32 103=f32->i64
//   104=f32->u8  105=f32->u32 106=(x!=0)->bool
// float->int truncates toward zero and saturates to the dst range (matches
// Rust `as`, i.e. rlx-cpu); NaN maps to 0.

__device__ __forceinline__ float rlx_unary_eval(float x, unsigned int op) {
    if (op < 100u) {
        return rlx_activation_apply(op, x);
    }
    switch (op) {
        // f32 -> int: truncate toward zero, saturate to dst range, NaN -> 0.
        case 100: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), -128.0f), 127.0f);
        case 101: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), -32768.0f), 32767.0f);
        case 102: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), -2147483648.0f), 2147483647.0f);
        case 103: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), -9223372036854775808.0f), 9223372036854775807.0f);
        case 104: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), 0.0f), 255.0f);
        case 105: return isnan(x) ? 0.0f : fminf(fmaxf(truncf(x), 0.0f), 4294967295.0f);
        // -> Bool: x != 0 ? 1 : 0 (NaN is non-zero -> 1, matching Rust).
        case 106: return (x != 0.0f) ? 1.0f : 0.0f;
        default: return x;
    }
}

extern "C" __global__ void unary(
    float* arena,
    unsigned int n,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int op
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    arena[out_off + i] = rlx_unary_eval(arena[in_off + i], op);
}

// Strided input view (`row_elems` contiguous elements every `row_stride`); writes
// contiguous `n`-element output.
extern "C" __global__ void unary_strided(
    float* arena,
    unsigned int n,
    unsigned int row_elems,
    unsigned int row_stride,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int op
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int row = i / row_elems;
    unsigned int col = i - row * row_elems;
    arena[out_off + i] = rlx_unary_eval(arena[in_off + row * row_stride + col], op);
}
