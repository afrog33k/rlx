// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HIP kernel source strings (shared CUDA/HIP `.cu` + AMD-only MFMA).

pub use rlx_gpu_kernels::*;

pub use rlx_gpu_kernels::rocm::DEQUANT_GROUPED_WMMA_GGUF_HIP;
pub use rlx_gpu_kernels::rocm::GATED_DELTA_NET_CHUNK32_WMMA_HIP;
pub use rlx_gpu_kernels::rocm::GEMV_SPLITK_CU;
pub use rlx_gpu_kernels::rocm::MATMUL_MFMA_CU;

/// Wave 43 RDNA3/4 Wave32 WMMA FlashAttention-2 Prefill + GQA-Shared Split-KV Decode.
pub const ATTENTION_WMMA_ROCM_HIP: &str =
    include_str!("../../../rlx-gpu-kernels/kernels/rocm/attention_wmma_rocm.hip");

/// Wave 43 RDNA3/4 SOTA GGUF Decode & Verify GEMV/MoE kernels.
pub const DEQUANT_DECODE_ROCM_HIP: &str =
    include_str!("../../../rlx-gpu-kernels/kernels/rocm/dequant_decode_rocm.hip");

/// HIP entry points compiled from shared sources (+ `matmul_mfma`).
/// Includes the on-device complex-simulation kernels `complex_cast` +
/// `binary_c64` + Wirtinger trio (`complex_norm_sq` /
/// `complex_norm_sq_backward` / `conjugate_c64`) (shared CUDA-C, compiled
/// via hipRTC) and real-INT8 `q_matmul` / `q_conv2d`, plus the on-device ONNX
/// ND indexing set (`gather_nd_f32` / `gather_elements_f32` /
/// `scatter_elements_f32` / `scatter_nd_reduce_f32` / `copy_sanitize_f32`).
pub const KERNEL_COUNT: usize = 82;
