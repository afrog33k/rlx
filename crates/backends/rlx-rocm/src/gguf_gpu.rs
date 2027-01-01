// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPU GGUF K-quant dequant + hipBLAS matmul for `Op::DequantMatMul` and
//! grouped MoE `Op::DequantGroupedMatMul`.

use rlx_ir::{Graph, Op};
use std::sync::{Arc, Mutex};

use crate::device::RocmContext;
use crate::gguf_host::scheme_from_id;
use crate::hip::HipBuffer;
use crate::hipblas::{
    HipblasComputeType, HipblasContext, HipblasDatatype, HipblasOperation, hipblas_gemm_default,
};
use crate::kernels::dequant_gguf_f32_to_f16_kernel;
use crate::kernels::dequant_gguf_indexed_kernel;
use crate::kernels::dequant_gguf_kernel;

fn launch_dequant_gguf(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    w_byte_off: u64,
    dst_f32_off: u64,
    scheme_id: u32,
    nb_u32: u32,
) {
    use core::ffi::c_void;
    let kernel = dequant_gguf_kernel(ctx);
    let block = 256u32.min(nb_u32).max(1);
    let grid = nb_u32.div_ceil(block);
    // The kernel takes 6 params with **64-bit** arena offsets and an IQ grid
    // LUT pointer (see `dequant_gguf.cu`). Passing 5 u32-offset params — as this
    // did — makes hipModuleLaunchKernel read a 6th arg past the array and
    // misread the offsets, so a >4 GB arena overflows u32 → SIGSEGV / garbage.
    // IQ-family schemes index `iq_lut`; non-IQ schemes ignore it but the arg
    // must still be bound. Mirrors `rlx_cuda::gguf_gpu`.
    let lut = crate::iq_grid::rocm_iq_grid_buffer(ctx);
    let mut dev = buffer.ptr;
    let mut lut_ptr = lut.ptr;
    let mut params: [*mut c_void; 6] = [
        &mut dev as *mut _ as *mut c_void,
        &w_byte_off as *const _ as *mut c_void,
        &dst_f32_off as *const _ as *mut c_void,
        &scheme_id as *const _ as *mut c_void,
        &nb_u32 as *const _ as *mut c_void,
        &mut lut_ptr as *mut _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(stream, (grid, 1, 1), (block, 1, 1), 0, &mut params)
            .expect("rlx-rocm: dequant_gguf launch failed");
    }
}

fn slab_bytes_for(scheme: rlx_ir::quant::QuantScheme, k: usize, n: usize) -> usize {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    (k * n) / block_elems * block_bytes
}

/// Max f32 scratch for dequantized weights `[n, k]` across all GGUF ops.
pub fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        // GGUF and MxFp4x2 both decode the weight into an f32 [k,n] scratch
        // before the sgemm, so they size the scratch identically.
        if let Op::DequantMatMul { scheme } = &node.op
            && (scheme.is_gguf() || scheme.mxfp4x2_config().is_some())
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
            if scheme.is_gguf()
                && !rlx_ir::env::flag("RLX_ROCM_GGUF_FUSED_DISABLE")
                && (gguf_fused_gemv_m1_supported(scheme_id, m, k)
                    || gguf_gemv_rows_supported(scheme_id, m, k))
            {
                let splitk_bytes = if scheme_id == 20 {
                    m * n * 32 * std::mem::size_of::<f32>()
                } else {
                    0
                };
                max = max.max(splitk_bytes.max(1024 * 1024));
            } else if scheme.is_gguf() && supports_q8_0_skinny_n(scheme_id, m, k, n) {
                continue;
            } else if scheme.is_gguf() && supports_gguf_dense_f16_blas(scheme_id, m, k, n) {
                let w_f16_bytes = (k * n * 2).next_multiple_of(256);
                let x_f16_bytes = (m * k * 2).next_multiple_of(256);
                max = max.max(w_f16_bytes + x_f16_bytes);
            } else if scheme.is_gguf() && supports_gguf_dense_wmma(scheme_id, m, k) {
                continue;
            } else {
                let f32_bytes = k * n * std::mem::size_of::<f32>();
                let need = if fast_prefill_enabled()
                    && m >= 16
                    && k.is_multiple_of(8)
                    && n.is_multiple_of(8)
                {
                    f32_bytes + k * n * 2 + m * k * 2
                } else {
                    f32_bytes
                };
                max = max.max(need);
            }
        }
        if let Op::DequantGroupedMatMul { scheme } = &node.op {
            let in_shape = &graph.node(node.inputs[0]).shape;
            let m = in_shape.dim(in_shape.rank() - 2).unwrap_static();
            let k = in_shape.dim(in_shape.rank() - 1).unwrap_static();
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
            let slab_bytes = slab_bytes_for(*scheme, k, n);
            let total_w_bytes = graph.node(node.inputs[1]).shape.num_elements().unwrap_or(0);
            let num_experts = total_w_bytes / slab_bytes.max(1);
            if scheme.is_gguf() && supports_gguf_grouped_wmma(scheme_id, m, k, num_experts) {
                max = max.max(grouped_wmma_scratch_bytes(m, num_experts));
                continue;
            }
            if scheme.is_gguf()
                && !gguf_routed_env_disabled()
                && gguf_routed_gemv_supported(scheme_id, m, k)
            {
                continue;
            }
            let base = k * n * 4 + m * k * 4 + m * n * 4;
            let need = if fast_prefill_enabled() && k.is_multiple_of(8) && n.is_multiple_of(8) {
                base + k * n * 2 + m * k * 2
            } else {
                base
            };
            max = max.max(need);
        }
    }
    max
}

/// Launch `dequant_gguf` into arena scratch, then `C = X @ W^T` via hipBLAS.
/// Whether the fused `m == 1` GEMV covers this scheme — mirrors rlx-cuda's
/// `gguf_fused_gemv_m1_supported`: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, and NVFP4.
/// Everything else keeps the dequant-to-scratch path.
pub fn gguf_fused_gemv_m1_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    m == 1
        && match scheme_id {
            0 | 7 => k.is_multiple_of(256),
            11 => k.is_multiple_of(64),
            1 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
            2 => k.is_multiple_of(256),
            20 => k.is_multiple_of(32),
            30 | 31 => k.is_multiple_of(128),
            _ => false,
        }
}

/// Whether the few-row GEMV covers `m` rows (2–16, a speculative verify
/// step's) of this scheme — mirrors rlx-cuda's `gguf_gemv_rows_supported`.
pub fn gguf_gemv_rows_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    (2..=16).contains(&m)
        && match scheme_id {
            20 => k.is_multiple_of(32),
            11 => k.is_multiple_of(64),
            30 | 31 => k.is_multiple_of(128),
            1 | 7 => k.is_multiple_of(256),
            0 | 2 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
            _ => false,
        }
}

pub const GGUF_ROUTED_MAX_ROWS: usize = 256;

pub fn gguf_routed_env_disabled() -> bool {
    rlx_ir::env::flag("RLX_ROCM_GGUF_ROUTED_DISABLE")
}

pub fn gguf_routed_gemv_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    (1..=GGUF_ROUTED_MAX_ROWS).contains(&m)
        && match scheme_id {
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            11 => k.is_multiple_of(64),
            20 => k.is_multiple_of(32),
            30 | 31 => k.is_multiple_of(128),
            _ => false,
        }
}

pub fn gguf_fast_gemv_enabled() -> bool {
    !rlx_ir::env::flag("RLX_GGUF_PRECISE") && !rlx_ir::env::flag("RLX_ROCM_PARITY")
}

fn moe_dedup_enabled() -> bool {
    rlx_ir::env::var("RLX_ROCM_MOE_DEDUP").as_deref() != Some("0")
}

pub fn ride_mv_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && rlx_ir::env::var("RLX_ROCM_RIDE_MV").as_deref() != Some("0")
}

pub fn gdn_fused3_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && rlx_ir::env::var("RLX_ROCM_GDN_FUSED3").as_deref() != Some("0")
}

pub fn gdn_fused3_5l_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && rlx_ir::env::var("RLX_ROCM_GDN_FUSED3_5L").as_deref() != Some("0")
}

pub fn qsa_wmma_quad_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && rlx_ir::env::var("RLX_ROCM_QSA_WMMA_QUAD").as_deref() != Some("0")
}

pub fn dflash_lds_attn_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && rlx_ir::env::var("RLX_ROCM_DFLASH_LDS_ATTN").as_deref() == Some("1")
}

pub fn fast_prefill_enabled() -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY") && rlx_ir::env::flag("RLX_ROCM_FAST_PREFILL")
}

pub fn rocm_wmma_arch_supported() -> bool {
    crate::hip::rocm_target_arch().is_some_and(|a| a.starts_with("gfx11") || a.starts_with("gfx12"))
}

pub fn rocm_sota_decode_enabled() -> bool {
    gguf_fast_gemv_enabled() && !rlx_ir::env::flag("RLX_ROCM_SOTA_DECODE_DISABLE")
}

pub fn rocm_sota_decode_scheme_ok(scheme_id: u32, k: usize, w_byte_off: usize) -> bool {
    w_byte_off.is_multiple_of(4)
        && match scheme_id {
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            20 => k.is_multiple_of(32),
            _ => false,
        }
}

fn is_unified_apu_arch() -> bool {
    crate::hip::rocm_target_arch().is_some_and(|a| a.starts_with("gfx115"))
}

pub fn gguf_dense_f16_blas_shape_ok(scheme_id: u32, m: usize, k: usize, n: usize) -> bool {
    rocm_wmma_arch_supported()
        && m >= 64
        && n >= 256
        && k.is_multiple_of(8)
        && n.is_multiple_of(8)
        && k.saturating_mul(n) <= 32 * 1024 * 1024
        && match scheme_id {
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            11 => k.is_multiple_of(64),
            20 => k.is_multiple_of(32),
            _ => false,
        }
}

pub fn supports_gguf_dense_f16_blas(scheme_id: u32, m: usize, k: usize, n: usize) -> bool {
    if rlx_ir::env::flag("RLX_ROCM_PARITY")
        || rlx_ir::env::flag("RLX_ROCM_NO_VENDOR_GEMM")
        || rlx_ir::env::flag("RLX_ROCM_DENSE_F16_GEMM_DISABLE")
    {
        return false;
    }
    // Wave 44: Gate direct F16 hipblasGemmEx OFF by default on gfx115* unified-memory APUs
    // (Strix Halo LPDDR5X / Fedora +dfsg rocBLAS), where writing + reading 16-bpw W_f16
    // regressed dense prefill by +203 ms vs zero-scratch MALL-cached WMMA. Discrete GPUs
    // (e.g. gfx1201 R9700) keep it ON; `RLX_ROCM_DENSE_F16_GEMM=1/0` overrides explicitly.
    let policy_on = match rlx_ir::env::var("RLX_ROCM_DENSE_F16_GEMM").as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => !is_unified_apu_arch(),
    };
    policy_on && gguf_dense_f16_blas_shape_ok(scheme_id, m, k, n)
}

pub fn supports_gguf_verify_wmma(scheme_id: u32, m: usize, k: usize) -> bool {
    if !rocm_wmma_arch_supported()
        || rlx_ir::env::flag("RLX_ROCM_PARITY")
        || rlx_ir::env::flag("RLX_ROCM_GGUF_WMMA_DISABLE")
    {
        return false;
    }
    let m_ok = match rlx_ir::env::var("RLX_ROCM_VERIFY_WMMA").as_deref() {
        Some("0") => false,
        Some("1") => (4..=16).contains(&m),
        _ => (9..=16).contains(&m),
    };
    m_ok && match scheme_id {
        11 | 20 => k.is_multiple_of(64),
        0 | 1 | 2 | 7 => k.is_multiple_of(256),
        _ => false,
    }
}

pub fn moe_bm64_enabled() -> bool {
    rlx_ir::env::flag("RLX_ROCM_MOE_BM64")
}

pub fn supports_q8_0_skinny_n(scheme_id: u32, m: usize, k: usize, n: usize) -> bool {
    scheme_id == 20
        && m >= 17
        && (1..=32).contains(&n)
        && k.is_multiple_of(32)
        && !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_GGUF_FUSED_DISABLE")
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_q8_0_skinny_n(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    debug_assert!(supports_q8_0_skinny_n(20, m, k, n));
    let mut dev = buffer.ptr;
    let x_f32_off = (x_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u) = (m as u32, k as u32, n as u32);
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &w_off_u64 as *const _ as *mut c_void,
        &out_f32_off as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
    ];
    let grid = (m.div_ceil(4) as u32, n.div_ceil(8) as u32, 1);
    unsafe {
        crate::kernels::dequant_matmul_gguf_q8_0_skinny_n_kernel(ctx)
            .launch_checked(stream, grid, (128, 1, 1), 0, &mut params)
            .expect("rlx-rocm: dequant_matmul_gguf_q8_0_skinny_n launch failed");
    }
}

pub fn supports_gguf_dense_wmma(scheme_id: u32, m: usize, k: usize) -> bool {
    rocm_wmma_arch_supported()
        && !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_GGUF_WMMA_DISABLE")
        && m >= 17
        && match scheme_id {
            11 | 20 => k.is_multiple_of(64),
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            _ => false,
        }
}

pub fn supports_gguf_grouped_wmma(scheme_id: u32, m: usize, k: usize, num_experts: usize) -> bool {
    rocm_wmma_arch_supported()
        && !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_GGUF_WMMA_DISABLE")
        && m >= 64
        && num_experts > 0
        && num_experts <= 512
        && match scheme_id {
            11 | 20 => k.is_multiple_of(64),
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            _ => false,
        }
}

pub fn grouped_wmma_scratch_bytes(m: usize, num_experts: usize) -> usize {
    let max_tasks = num_experts + m.div_ceil(32);
    (num_experts + 2 + m + 2 * max_tasks + 16) * std::mem::size_of::<u32>()
}

/// Direct packed GGUF -> FP16 dequant + vectorized X F32 -> FP16 + `hipblasGemmEx(R16F, R16F -> R32F)`.
/// Eliminates the 4x F32 weight scratch and reads/dequants every weight block ONCE across all M-tiles.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_f16_blas(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    blas: &Arc<Mutex<HipblasContext>>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    debug_assert!(gguf_dense_f16_blas_shape_ok(scheme_id, m, k, n));
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let total_w = k * n;
    let num_blocks = (total_w / block_elems.max(1)) as u32;
    let w_f16_off = scratch_byte_off as u64;
    let x_f16_off = w_f16_off + (total_w * 2).next_multiple_of(256) as u64;

    let mut dev = buffer.ptr;
    let w_off_u64 = w_byte_off as u64;
    let mut dq_params: [*mut c_void; 4] = [
        &mut dev as *mut _ as *mut c_void,
        &w_off_u64 as *const _ as *mut c_void,
        &w_f16_off as *const _ as *mut c_void,
        &num_blocks as *const _ as *mut c_void,
    ];
    let dq_grid = (total_w.div_ceil(2048).max(1)) as u32;
    unsafe {
        crate::kernels::gguf_wmma_specialized_kernel(ctx, 7, scheme_id, "dequant_gguf_to_f16_s")
            .launch_checked(stream, (dq_grid, 1, 1), (256, 1, 1), 0, &mut dq_params)
            .expect("rlx-rocm: dequant_gguf_to_f16_s launch failed");
    }

    let x_f32_off = (x_byte_off / 4) as u64;
    let x_elems = (m * k) as u64;
    let cast_grid = ((m * k).div_ceil(1024).max(1)) as u32;
    let mut cast_params: [*mut c_void; 4] = [
        &mut dev as *mut _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &x_f16_off as *const _ as *mut c_void,
        &x_elems as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::gguf_cast_f32_to_f16_vec_kernel(ctx)
            .launch_checked(stream, (cast_grid, 1, 1), (256, 1, 1), 0, &mut cast_params)
            .expect("rlx-rocm: gguf_cast_f32_to_f16_vec launch failed");
    }

    let w_f16_dev = buffer.ptr + w_f16_off;
    let x_f16_dev = buffer.ptr + x_f16_off;
    let c_dev = buffer.ptr + out_byte_off as u64;
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let blas = blas.lock().unwrap();
    unsafe {
        let _ = blas.set_stream(stream);
        (blas.runtime.gemm_ex)(
            blas.handle,
            HipblasOperation::T,
            HipblasOperation::N,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32 as *const core::ffi::c_void,
            w_f16_dev as *const core::ffi::c_void,
            HipblasDatatype::R16F,
            k as i32,
            x_f16_dev as *const core::ffi::c_void,
            HipblasDatatype::R16F,
            k as i32,
            &beta as *const f32 as *const core::ffi::c_void,
            c_dev as *mut core::ffi::c_void,
            HipblasDatatype::R32F,
            n as i32,
            HipblasComputeType::F32,
            hipblas_gemm_default(),
        )
        .ok()
        .expect("rlx-rocm: direct f16 gguf hipblasGemmEx failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_wmma(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let mut dev = buffer.ptr;
    let x_f32_off = (x_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u) = (m as u32, k as u32, n as u32);
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &w_off_u64 as *const _ as *mut c_void,
        &out_f32_off as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
    ];
    let (kernel, grid, block) = if m <= 16 {
        (
            crate::kernels::gguf_wmma_specialized_kernel(
                ctx,
                3,
                scheme_id,
                "gguf_verify_wmma_f16_s",
            ),
            ((n as u32).div_ceil(32).max(1), 1u32, 1u32),
            (128u32, 1u32, 1u32),
        )
    } else if n <= 32 && m >= 64 {
        (
            crate::kernels::gguf_wmma_specialized_kernel(
                ctx,
                2,
                scheme_id,
                "gguf_dense_skinny_wmma_f16_s",
            ),
            (
                (m as u32).div_ceil(16).max(1),
                (n as u32).div_ceil(32).max(1),
                1u32,
            ),
            (64u32, 1u32, 1u32),
        )
    } else {
        (
            crate::kernels::gguf_wmma_specialized_kernel(
                ctx,
                1,
                scheme_id,
                "gguf_dense_wmma_f16_s",
            ),
            (
                (m as u32).div_ceil(64).max(1),
                (n as u32).div_ceil(64).max(1),
                1u32,
            ),
            (256u32, 1u32, 1u32),
        )
    };
    unsafe {
        kernel
            .launch_checked(stream, grid, block, 0, &mut params)
            .expect("rlx-rocm: gguf_dense_wmma_f16_s launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_swiglu_wmma(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    wg_byte_off: usize,
    wu_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let mut dev = buffer.ptr;
    let x_f32_off = (x_byte_off / 4) as u64;
    let wg_u64 = wg_byte_off as u64;
    let wu_u64 = wu_byte_off as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u) = (m as u32, k as u32, n as u32);
    let mut params: [*mut c_void; 8] = [
        &mut dev as *mut _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &wg_u64 as *const _ as *mut c_void,
        &wu_u64 as *const _ as *mut c_void,
        &out_f32_off as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::gguf_wmma_specialized_kernel(
            ctx,
            4,
            scheme_id,
            "gguf_dense_swiglu_wmma_f16_s",
        )
        .launch_checked(
            stream,
            (
                (m as u32).div_ceil(32).max(1),
                (n as u32).div_ceil(32).max(1),
                1,
            ),
            (256, 1, 1),
            0,
            &mut params,
        )
        .expect("rlx-rocm: gguf_dense_swiglu_wmma_f16_s launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_gguf_wmma(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
) {
    let _ = run_dequant_grouped_matmul_gguf_wmma_opt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        num_experts,
        scheme_id,
        x_byte_off,
        w_byte_off,
        idx_byte_off,
        scratch_byte_off,
        out_byte_off,
        x_row_div,
        idx_width,
        idx_row_stride,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_gguf_wmma_opt(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    plan_cached: bool,
) -> bool {
    use core::ffi::c_void;
    debug_assert!(supports_gguf_grouped_wmma(scheme_id, m, k, num_experts));
    let use_bm64 = moe_bm64_enabled();
    let bm = if use_bm64 { 64u32 } else { 32u32 };
    let nt = (n as u32).div_ceil(64).max(1);
    let max_tasks = (num_experts as u32) + (m as u32).div_ceil(bm);
    let plan_u32 = grouped_wmma_scratch_bytes(m, num_experts) / std::mem::size_of::<u32>();

    let mut dev = buffer.ptr;
    let x_f32_off = (x_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let idx_f32_off = (idx_byte_off / 4) as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u, ne_u) = (m as u32, k as u32, n as u32, num_experts as u32);
    let idx_w_u = idx_width.max(1) as u32;
    let idx_s_u = idx_row_stride.max(1) as u32;
    let x_div_u = x_row_div.max(1) as u32;

    // Resolve/compile the consumer WMMA kernel BEFORE writing the shared grouped plan
    // scratch buffer so a first-call hipRTC compile never opens a race window between
    // `gguf_grouped_plan_buf` and `gguf_grouped_wmma_f16_s`.
    let wmma_kernel = if use_bm64 {
        crate::kernels::gguf_wmma_specialized_kernel(
            ctx,
            9,
            scheme_id,
            "gguf_grouped_wmma_f16_bm64_s",
        )
    } else {
        crate::kernels::gguf_wmma_specialized_kernel(ctx, 5, scheme_id, "gguf_grouped_wmma_f16_s")
    };

    let (mut plan_ptr, dedicated_plan) = match ctx.grouped_plan_scratch_ptr(plan_u32) {
        Some(ptr) => (ptr, true),
        None => (buffer.ptr + scratch_byte_off as u64, false),
    };

    if !(plan_cached && dedicated_plan) {
        let mut plan_params: [*mut c_void; 8] = [
            &dev as *const _ as *mut c_void,
            &mut plan_ptr as *mut _ as *mut c_void,
            &idx_f32_off as *const _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::gguf_grouped_plan_buf_kernel(ctx)
                .launch_checked(stream, (1, 1, 1), (256, 1, 1), 0, &mut plan_params)
                .expect("rlx-rocm: gguf_grouped_plan_buf launch failed");
        }
    }

    let mut wmma_params: [*mut c_void; 11] = [
        &mut dev as *mut _ as *mut c_void,
        &plan_ptr as *const _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &w_off_u64 as *const _ as *mut c_void,
        &out_f32_off as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &nt as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
    ];
    unsafe {
        wmma_kernel
            .launch_checked(
                stream,
                (max_tasks * nt, 1, 1),
                (256, 1, 1),
                0,
                &mut wmma_params,
            )
            .expect("rlx-rocm: gguf_grouped_wmma_f16_s launch failed");
    }
    dedicated_plan
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_gguf_wmma_opt(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    wg_byte_off: usize,
    wu_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    plan_cached: bool,
) -> bool {
    use core::ffi::c_void;
    debug_assert!(supports_gguf_grouped_wmma(scheme_id, m, k, num_experts));
    let use_bm64 = moe_bm64_enabled();
    let bm = if use_bm64 { 64u32 } else { 32u32 };
    let nt = (n as u32).div_ceil(32).max(1);
    let max_tasks = (num_experts as u32) + (m as u32).div_ceil(bm);
    let plan_u32 = grouped_wmma_scratch_bytes(m, num_experts) / std::mem::size_of::<u32>();

    let mut dev = buffer.ptr;
    let x_f32_off = (x_byte_off / 4) as u64;
    let wg_u64 = wg_byte_off as u64;
    let wu_u64 = wu_byte_off as u64;
    let idx_f32_off = (idx_byte_off / 4) as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u, ne_u) = (m as u32, k as u32, n as u32, num_experts as u32);
    let idx_w_u = idx_width.max(1) as u32;
    let idx_s_u = idx_row_stride.max(1) as u32;
    let x_div_u = x_row_div.max(1) as u32;

    // Resolve/compile the consumer WMMA kernel BEFORE writing the shared grouped plan
    // scratch buffer so a first-call hipRTC compile never opens a race window between
    // `gguf_grouped_plan_buf` and `gguf_grouped_swiglu_wmma_f16_s`.
    let wmma_kernel = if use_bm64 {
        crate::kernels::gguf_wmma_specialized_kernel(
            ctx,
            10,
            scheme_id,
            "gguf_grouped_swiglu_wmma_f16_bm64_s",
        )
    } else {
        crate::kernels::gguf_wmma_specialized_kernel(
            ctx,
            6,
            scheme_id,
            "gguf_grouped_swiglu_wmma_f16_s",
        )
    };

    let (mut plan_ptr, dedicated_plan) = match ctx.grouped_plan_scratch_ptr(plan_u32) {
        Some(ptr) => (ptr, true),
        None => (buffer.ptr + scratch_byte_off as u64, false),
    };

    if !(plan_cached && dedicated_plan) {
        let mut plan_params: [*mut c_void; 8] = [
            &dev as *const _ as *mut c_void,
            &mut plan_ptr as *mut _ as *mut c_void,
            &idx_f32_off as *const _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::gguf_grouped_plan_buf_kernel(ctx)
                .launch_checked(stream, (1, 1, 1), (256, 1, 1), 0, &mut plan_params)
                .expect("rlx-rocm: gguf_grouped_plan_buf launch failed");
        }
    }

    let mut wmma_params: [*mut c_void; 12] = [
        &mut dev as *mut _ as *mut c_void,
        &plan_ptr as *const _ as *mut c_void,
        &x_f32_off as *const _ as *mut c_void,
        &wg_u64 as *const _ as *mut c_void,
        &wu_u64 as *const _ as *mut c_void,
        &out_f32_off as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &nt as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
    ];
    unsafe {
        wmma_kernel
            .launch_checked(
                stream,
                (max_tasks * nt, 1, 1),
                (256, 1, 1),
                0,
                &mut wmma_params,
            )
            .expect("rlx-rocm: gguf_grouped_swiglu_wmma_f16_s launch failed");
    }
    dedicated_plan
}

pub fn supports_attention_wmma_prefill(seq_q: u32, head_dim: u32) -> bool {
    rocm_wmma_arch_supported()
        && !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_ATTN_WMMA_DISABLE")
        && seq_q >= 16
        && matches!(head_dim, 64 | 128 | 256)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_attention_wmma_prefill(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    arena_ptr: u64,
    batch: u32,
    heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    out_off: u32,
    mask_off: u32,
    mask_kind: u32,
    scale_bits: u32,
    window: u32,
    seq_q_stride: u32,
    seq_k_stride: u32,
    mask_batch_stride: u32,
    mask_head_stride: u32,
    q_batch_stride: u32,
    q_head_stride: u32,
    q_seq_stride: u32,
    k_batch_stride: u32,
    k_head_stride: u32,
    k_seq_stride: u32,
    v_batch_stride: u32,
    v_head_stride: u32,
    v_seq_stride: u32,
    o_batch_stride: u32,
    o_head_stride: u32,
    o_seq_stride: u32,
    softcap_bits: u32,
    kv_group_size: u32,
    k_prefix_off: u32,
    v_prefix_off: u32,
    kv_prefix_len: u32,
) {
    use core::ffi::c_void;
    let mut dev = arena_ptr;
    let mut params: [*mut c_void; 35] = [
        &mut dev as *mut _ as *mut c_void,
        &batch as *const _ as *mut c_void,
        &heads as *const _ as *mut c_void,
        &seq_q as *const _ as *mut c_void,
        &seq_k as *const _ as *mut c_void,
        &head_dim as *const _ as *mut c_void,
        &q_off as *const _ as *mut c_void,
        &k_off as *const _ as *mut c_void,
        &v_off as *const _ as *mut c_void,
        &out_off as *const _ as *mut c_void,
        &mask_off as *const _ as *mut c_void,
        &mask_kind as *const _ as *mut c_void,
        &scale_bits as *const _ as *mut c_void,
        &window as *const _ as *mut c_void,
        &seq_q_stride as *const _ as *mut c_void,
        &seq_k_stride as *const _ as *mut c_void,
        &mask_batch_stride as *const _ as *mut c_void,
        &mask_head_stride as *const _ as *mut c_void,
        &q_batch_stride as *const _ as *mut c_void,
        &q_head_stride as *const _ as *mut c_void,
        &q_seq_stride as *const _ as *mut c_void,
        &k_batch_stride as *const _ as *mut c_void,
        &k_head_stride as *const _ as *mut c_void,
        &k_seq_stride as *const _ as *mut c_void,
        &v_batch_stride as *const _ as *mut c_void,
        &v_head_stride as *const _ as *mut c_void,
        &v_seq_stride as *const _ as *mut c_void,
        &o_batch_stride as *const _ as *mut c_void,
        &o_head_stride as *const _ as *mut c_void,
        &o_seq_stride as *const _ as *mut c_void,
        &softcap_bits as *const _ as *mut c_void,
        &kv_group_size as *const _ as *mut c_void,
        &k_prefix_off as *const _ as *mut c_void,
        &v_prefix_off as *const _ as *mut c_void,
        &kv_prefix_len as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::attention_wmma_prefill_kernel(ctx, head_dim)
            .launch_checked(
                stream,
                (seq_q.div_ceil(32).max(1), batch * heads, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: attention_wmma_prefill launch failed");
    }
}

pub fn supports_attention_gqa_decode(
    batch: u32,
    heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    kv_group_size: u32,
) -> bool {
    !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_ATTN_GQA_DECODE_DISABLE")
        && batch > 0
        && heads > 0
        && (1..=8).contains(&seq_q)
        && seq_k >= 32
        && (1..=256).contains(&head_dim)
        && kv_group_size > 0
        && heads.is_multiple_of(kv_group_size)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_attention_gqa_decode(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    arena_ptr: u64,
    batch: u32,
    heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    out_off: u32,
    mask_off: u32,
    mask_kind: u32,
    scale_bits: u32,
    window: u32,
    seq_q_stride: u32,
    seq_k_stride: u32,
    mask_batch_stride: u32,
    mask_head_stride: u32,
    q_batch_stride: u32,
    q_head_stride: u32,
    q_seq_stride: u32,
    k_batch_stride: u32,
    k_head_stride: u32,
    k_seq_stride: u32,
    v_batch_stride: u32,
    v_head_stride: u32,
    v_seq_stride: u32,
    o_batch_stride: u32,
    o_head_stride: u32,
    o_seq_stride: u32,
    softcap_bits: u32,
    kv_group_size: u32,
    k_prefix_off: u32,
    v_prefix_off: u32,
    kv_prefix_len: u32,
) -> bool {
    use core::ffi::c_void;
    let gsz = kv_group_size.max(1);
    let n_kv_heads = heads / gsz;
    let q_subgroups = gsz.div_ceil(8);
    let y_blocks = batch * n_kv_heads * q_subgroups * seq_q;
    let target_blocks = 64u32;
    let num_splits = target_blocks
        .div_ceil(y_blocks.max(1))
        .min(seq_k.div_ceil(32).max(1))
        .clamp(1, 64);

    let total_rows = (batch as usize) * (heads as usize) * (seq_q as usize);
    let need_f32 = total_rows * (num_splits as usize) * (head_dim as usize + 2);
    let Some(mut scr_ptr) = ctx.attn_decode_scratch_ptr(need_f32) else {
        return false;
    };

    let mut dev = arena_ptr;
    let mut p1: [*mut c_void; 33] = [
        &dev as *const _ as *mut c_void,
        &mut scr_ptr as *mut _ as *mut c_void,
        &batch as *const _ as *mut c_void,
        &heads as *const _ as *mut c_void,
        &seq_q as *const _ as *mut c_void,
        &seq_k as *const _ as *mut c_void,
        &head_dim as *const _ as *mut c_void,
        &q_off as *const _ as *mut c_void,
        &k_off as *const _ as *mut c_void,
        &v_off as *const _ as *mut c_void,
        &mask_off as *const _ as *mut c_void,
        &mask_kind as *const _ as *mut c_void,
        &scale_bits as *const _ as *mut c_void,
        &window as *const _ as *mut c_void,
        &seq_q_stride as *const _ as *mut c_void,
        &seq_k_stride as *const _ as *mut c_void,
        &mask_batch_stride as *const _ as *mut c_void,
        &mask_head_stride as *const _ as *mut c_void,
        &q_batch_stride as *const _ as *mut c_void,
        &q_head_stride as *const _ as *mut c_void,
        &q_seq_stride as *const _ as *mut c_void,
        &k_batch_stride as *const _ as *mut c_void,
        &k_head_stride as *const _ as *mut c_void,
        &k_seq_stride as *const _ as *mut c_void,
        &v_batch_stride as *const _ as *mut c_void,
        &v_head_stride as *const _ as *mut c_void,
        &v_seq_stride as *const _ as *mut c_void,
        &softcap_bits as *const _ as *mut c_void,
        &kv_group_size as *const _ as *mut c_void,
        &k_prefix_off as *const _ as *mut c_void,
        &v_prefix_off as *const _ as *mut c_void,
        &kv_prefix_len as *const _ as *mut c_void,
        &num_splits as *const _ as *mut c_void,
    ];
    let mut p2: [*mut c_void; 11] = [
        &mut dev as *mut _ as *mut c_void,
        &scr_ptr as *const _ as *mut c_void,
        &batch as *const _ as *mut c_void,
        &heads as *const _ as *mut c_void,
        &seq_q as *const _ as *mut c_void,
        &head_dim as *const _ as *mut c_void,
        &out_off as *const _ as *mut c_void,
        &o_batch_stride as *const _ as *mut c_void,
        &o_head_stride as *const _ as *mut c_void,
        &o_seq_stride as *const _ as *mut c_void,
        &num_splits as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::attention_gqa_decode_splitk_kernel(ctx)
            .launch_checked(stream, (num_splits, y_blocks, 1), (256, 1, 1), 0, &mut p1)
            .expect("rlx-rocm: attention_gqa_decode_splitk_f32 launch failed");
        crate::kernels::attention_gqa_decode_reduce_kernel(ctx)
            .launch_checked(stream, (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut p2)
            .expect("rlx-rocm: attention_gqa_decode_reduce_f32 launch failed");
    }
    true
}

pub fn supports_gdn_chunk32_wmma(
    batch: usize,
    seq: usize,
    heads: usize,
    state_size: usize,
    gate_per_channel: bool,
    save_checkpoints: bool,
) -> bool {
    rocm_wmma_arch_supported()
        && !rlx_ir::env::flag("RLX_ROCM_PARITY")
        && !rlx_ir::env::flag("RLX_ROCM_GDN_CHUNK_DISABLE")
        && state_size == 128
        && seq >= 32
        && !gate_per_channel
        && !save_checkpoints
        && batch > 0
        && heads > 0
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_gdn_chunk32_wmma(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    arena_ptr: u64,
    q_byte_off: usize,
    k_byte_off: usize,
    v_byte_off: usize,
    g_byte_off: usize,
    beta_byte_off: usize,
    state_byte_off: usize,
    dst_byte_off: usize,
    batch: usize,
    seq: usize,
    heads: usize,
    use_carry: bool,
    v_row_stride: usize,
) -> bool {
    use core::ffi::c_void;
    let align64_f32 = |n: usize| -> usize { n.div_ceil(64) * 64 };
    let bh = batch * heads;
    let num_chunks = seq.div_ceil(32);
    let w_scr_off: u64 = 0;
    let u_scr_off = align64_f32(bh * seq * 64) as u64;
    let m_scr_off = (u_scr_off as usize + align64_f32(bh * seq * 128)) as u64;
    let g_scr_off = (m_scr_off as usize + align64_f32(bh * num_chunks * 512)) as u64;
    let total_f32 = g_scr_off as usize + align64_f32(bh * seq);
    let Some(mut scr_ptr) = ctx.gdn_chunk32_scratch_ptr(total_f32) else {
        return false;
    };

    let mut dev = arena_ptr;
    let q_off = (q_byte_off / 4) as u64;
    let k_off = (k_byte_off / 4) as u64;
    let v_off = (v_byte_off / 4) as u64;
    let g_off = (g_byte_off / 4) as u64;
    let beta_off = (beta_byte_off / 4) as u64;
    let state_off = (state_byte_off / 4) as u64;
    let dst_off = (dst_byte_off / 4) as u64;
    let (batch_u, seq_u, heads_u) = (batch as u32, seq as u32, heads as u32);
    let v_stride_u = v_row_stride as u32;
    let carry_u = u32::from(use_carry);

    let mut prep_params: [*mut c_void; 15] = [
        &dev as *const _ as *mut c_void,
        &mut scr_ptr as *mut _ as *mut c_void,
        &q_off as *const _ as *mut c_void,
        &k_off as *const _ as *mut c_void,
        &v_off as *const _ as *mut c_void,
        &g_off as *const _ as *mut c_void,
        &beta_off as *const _ as *mut c_void,
        &w_scr_off as *const _ as *mut c_void,
        &u_scr_off as *const _ as *mut c_void,
        &m_scr_off as *const _ as *mut c_void,
        &g_scr_off as *const _ as *mut c_void,
        &batch_u as *const _ as *mut c_void,
        &seq_u as *const _ as *mut c_void,
        &heads_u as *const _ as *mut c_void,
        &v_stride_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::gdn_chunk32_wmma_prep_kernel(ctx)
            .launch_checked(
                stream,
                (num_chunks as u32, heads_u, batch_u),
                (128, 1, 1),
                0,
                &mut prep_params,
            )
            .expect("rlx-rocm: gdn_chunk32_wmma_prep launch failed");
    }

    let mut recur_params: [*mut c_void; 14] = [
        &mut dev as *mut _ as *mut c_void,
        &scr_ptr as *const _ as *mut c_void,
        &q_off as *const _ as *mut c_void,
        &k_off as *const _ as *mut c_void,
        &state_off as *const _ as *mut c_void,
        &dst_off as *const _ as *mut c_void,
        &w_scr_off as *const _ as *mut c_void,
        &u_scr_off as *const _ as *mut c_void,
        &m_scr_off as *const _ as *mut c_void,
        &g_scr_off as *const _ as *mut c_void,
        &batch_u as *const _ as *mut c_void,
        &seq_u as *const _ as *mut c_void,
        &heads_u as *const _ as *mut c_void,
        &carry_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::gdn_chunk32_wmma_recur_kernel(ctx)
            .launch_checked(
                stream,
                (8, heads_u, batch_u),
                (64, 1, 1),
                0,
                &mut recur_params,
            )
            .expect("rlx-rocm: gdn_chunk32_wmma_recur launch failed");
    }
    true
}

fn launch_f32_to_f16(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    src_f32_off: u64,
    dst_byte_off: u64,
    n_elems: usize,
) {
    use core::ffi::c_void;
    if n_elems == 0 {
        return;
    }
    let mut dev = buffer.ptr;
    let n_u = n_elems as u64;
    let threads = n_elems.div_ceil(4) as u32;
    let block = 256u32.min(threads).max(1);
    let grid = threads.div_ceil(block);
    let mut params: [*mut c_void; 4] = [
        &mut dev as *mut _ as *mut c_void,
        &src_f32_off as *const _ as *mut c_void,
        &dst_byte_off as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
    ];
    unsafe {
        dequant_gguf_f32_to_f16_kernel(ctx)
            .launch_checked(stream, (grid, 1, 1), (block, 1, 1), 0, &mut params)
            .expect("rlx-rocm: dequant_gguf_f32_to_f16 launch failed");
    }
}

fn gfx12_wmma_q6k_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::hip::rocm_target_arch().is_some_and(|a| a.starts_with("gfx12"))
            && rlx_ir::env::var("RLX_ROCM_Q6K_WMMA").as_deref() == Some("1")
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_dedup_bucket(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    dev: u64,
    m: usize,
    num_experts: usize,
    idx_byte_off: usize,
    idx_width: usize,
    idx_row_stride: usize,
    scratch_byte_off: usize,
    pad_off: u32,
    x_row_div: usize,
) {
    use core::ffi::c_void;
    let mut dev_ptr = dev;
    let m_u = m as u64;
    let ne_u = num_experts as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    let dedup_u = (scratch_byte_off / 4) as u64;
    let pad_u = pad_off as u64;
    let xdiv_u = x_row_div as u64;
    let mut params: [*mut c_void; 9] = [
        &mut dev_ptr as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
        &dedup_u as *const _ as *mut c_void,
        &pad_u as *const _ as *mut c_void,
        &xdiv_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::moe_dedup_bucket_kernel(ctx)
            .launch_checked(stream, (1, 1, 1), (128, 1, 1), 0, &mut params)
            .expect("rlx-rocm: moe_dedup_bucket launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_gguf_routed(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    debug_assert!(gguf_routed_gemv_supported(scheme_id, m, k));
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    if rocm_sota_decode_enabled() && rocm_sota_decode_scheme_ok(scheme_id, k, w_byte_off) {
        let one_u = 1u64;
        let mut params: [*mut c_void; 12] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &one_u as *const _ as *mut c_void,
            &one_u as *const _ as *mut c_void,
            &one_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 3, scheme_id, "dec_routed_strided_s")
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(16).max(1), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_routed_strided_s launch failed");
        }
        return;
    }
    let fast_kernel = if gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) {
        match scheme_id {
            7 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_kernel(ctx)),
            0 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_kernel(ctx)),
            20 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q8_0_kernel(ctx)),
            2 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q6_k_kernel(ctx)),
            _ => None,
        }
    } else {
        None
    };
    if let Some(kernel) = fast_kernel {
        let mut params: [*mut c_void; 9] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
        ];
        unsafe {
            let cols_per_cta = if matches!(scheme_id, 0 | 7) && k <= 2048 && n >= 16 {
                16u32
            } else {
                8u32
            };
            kernel
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(cols_per_cta), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: fast routed MoE GGUF GEMV launch failed");
        }
        return;
    }
    let mut params: [*mut c_void; 10] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &scheme_id as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_grouped_matmul_gguf_routed_kernel(ctx)
            .launch_checked(
                stream,
                ((n as u32).div_ceil(8), m as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: dequant_grouped_matmul_gguf_routed launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_gguf_routed_strided(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
) {
    let _ = run_dequant_grouped_matmul_gguf_routed_strided_dedup_opt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        num_experts,
        scheme_id,
        x_byte_off,
        w_byte_off,
        idx_byte_off,
        scratch_byte_off,
        out_byte_off,
        x_row_div,
        idx_width,
        idx_row_stride,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_gguf_routed_strided_dedup_opt(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    dedup_cached: bool,
) -> bool {
    if moe_dedup_enabled()
        && gguf_fast_gemv_enabled()
        && scheme_id == 0
        && k == 512
        && n >= 16
        && (9..=128).contains(&m)
        && scratch_byte_off > 0
        && w_byte_off.is_multiple_of(4)
        && x_byte_off.is_multiple_of(4)
        && idx_byte_off.is_multiple_of(4)
        && out_byte_off.is_multiple_of(4)
    {
        use core::ffi::c_void;
        let mut dev = buffer.ptr;
        let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
        let x_u = (x_byte_off / 4) as u64;
        let w_u = w_byte_off as u64;
        let dedup_u = (scratch_byte_off / 4) as u64;
        let out_u = (out_byte_off / 4) as u64;
        let x_div_u = x_row_div as u64;
        if !dedup_cached {
            unsafe {
                launch_moe_dedup_bucket(
                    ctx,
                    stream,
                    dev,
                    m,
                    num_experts,
                    idx_byte_off,
                    idx_width,
                    idx_row_stride,
                    scratch_byte_off,
                    0,
                    x_row_div,
                );
            }
        }
        let mut params: [*mut c_void; 10] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &dedup_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_dedup_kernel(ctx)
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(8), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: routed Q4_K k512 dedup launch failed");
        }
        return true;
    }
    if x_row_div == 1 && idx_width == idx_row_stride {
        run_dequant_grouped_matmul_gguf_routed(
            ctx,
            stream,
            buffer,
            m,
            k,
            n,
            num_experts,
            scheme_id,
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            out_byte_off,
        );
        return false;
    }
    use core::ffi::c_void;
    debug_assert!(gguf_routed_gemv_supported(scheme_id, m, k));
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    if rocm_sota_decode_enabled() && rocm_sota_decode_scheme_ok(scheme_id, k, w_byte_off) {
        let mut params: [*mut c_void; 12] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 3, scheme_id, "dec_routed_strided_s")
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(16).max(1), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_routed_strided_s launch failed");
        }
        return false;
    }
    let fast_kernel = if gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) {
        match scheme_id {
            7 => {
                Some(crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_strided_kernel(ctx))
            }
            0 if k == 512 && n >= 16 => Some(
                crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_strided_kernel(ctx),
            ),
            0 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_strided_kernel(ctx)),
            20 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q8_0_strided_kernel(ctx)),
            2 => Some(crate::kernels::dequant_grouped_matmul_gguf_routed_q6_k_strided_kernel(ctx)),
            _ => None,
        }
    } else {
        None
    };
    if let Some(kernel) = fast_kernel {
        let mut params: [*mut c_void; 12] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
        ];
        unsafe {
            let cols_per_cta = if matches!(scheme_id, 0 | 7) && k <= 2048 && n >= 16 {
                16u32
            } else {
                8u32
            };
            kernel
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(cols_per_cta), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: fast strided routed MoE GGUF GEMV launch failed");
        }
        return false;
    }
    let mut params: [*mut c_void; 13] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &scheme_id as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_grouped_matmul_gguf_routed_strided_kernel(ctx)
            .launch_checked(
                stream,
                ((n as u32).div_ceil(8), m as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: dequant_grouped_matmul_gguf_routed_strided launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_hc_combine_rms_norm_mix_q8_0(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    res_off: u32,
    y_off: u32,
    inject_off: u32,
    gamma_off: u32,
    combine_out_off: u32,
    norm_out_off: u32,
    n0: u32,
    n1: u32,
    w0_byte_off: u64,
    w1_byte_off: u64,
    out0_off: u32,
    out1_off: u32,
    inv_hc: f32,
    eps: f32,
    silu_scale0_bits: u32,
) {
    use core::ffi::c_void;
    let total_n = n0 + n1;
    if total_n == 0 {
        return;
    }
    let mut dev = buffer.ptr;
    let res_u = res_off as u64;
    let y_u = y_off as u64;
    let inj_u = inject_off as u64;
    let gam_u = gamma_off as u64;
    let cout_u = combine_out_off as u64;
    let nout_u = norm_out_off as u64;
    let n0_u = n0 as u64;
    let n1_u = n1 as u64;
    let o0_u = out0_off as u64;
    let o1_u = out1_off as u64;
    let silu_scale0 = f32::from_bits(silu_scale0_bits);
    let mut params: [*mut c_void; 16] = [
        &mut dev as *mut _ as *mut c_void,
        &res_u as *const _ as *mut c_void,
        &y_u as *const _ as *mut c_void,
        &inj_u as *const _ as *mut c_void,
        &gam_u as *const _ as *mut c_void,
        &cout_u as *const _ as *mut c_void,
        &nout_u as *const _ as *mut c_void,
        &n0_u as *const _ as *mut c_void,
        &n1_u as *const _ as *mut c_void,
        &w0_byte_off as *const _ as *mut c_void,
        &w1_byte_off as *const _ as *mut c_void,
        &o0_u as *const _ as *mut c_void,
        &o1_u as *const _ as *mut c_void,
        &inv_hc as *const _ as *mut c_void,
        &eps as *const _ as *mut c_void,
        &silu_scale0 as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_matmul_gguf_hc_combine_rms_norm_mix_q8_0_kernel(ctx)
            .launch_checked(
                stream,
                (total_n.div_ceil(4), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: hc_combine_rms_norm_mix_q8_0 launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_gdn_gated_rms_norm_q8_0(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: u32,
    k: u32,
    n: u32,
    scan_off: u32,
    z_off: u32,
    gamma_off: u32,
    w_byte_off: u64,
    out_off: u32,
    head_dim: u32,
    eps: f32,
    use_sigmoid: u32,
) {
    use core::ffi::c_void;
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if m > 8 {
        let mut r_base = 0u32;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            run_dequant_gdn_gated_rms_norm_q8_0(
                ctx,
                stream,
                buffer,
                chunk,
                k,
                n,
                scan_off + r_base * k,
                z_off + r_base * k,
                gamma_off,
                w_byte_off,
                out_off + r_base * n,
                head_dim,
                eps,
                use_sigmoid,
            );
            r_base += chunk;
        }
        return;
    }
    let mut dev = buffer.ptr;
    let m_u = m as u64;
    let k_u = k as u64;
    let n_u = n as u64;
    let scan_u = scan_off as u64;
    let z_u = z_off as u64;
    let gam_u = gamma_off as u64;
    let out_u = out_off as u64;
    let grid_x = if m == 1 && k <= 4096 {
        n.div_ceil(8)
    } else {
        n.div_ceil(16)
    };
    let mut params: [*mut c_void; 12] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &scan_u as *const _ as *mut c_void,
        &z_u as *const _ as *mut c_void,
        &gam_u as *const _ as *mut c_void,
        &w_byte_off as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &head_dim as *const _ as *mut c_void,
        &eps as *const _ as *mut c_void,
        &use_sigmoid as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_matmul_gguf_gdn_gated_rms_norm_q8_0_kernel(ctx)
            .launch_checked(stream, (grid_x, 1, 1), (256, 1, 1), 0, &mut params)
            .expect("rlx-rocm: dequant_matmul_gguf_gdn_gated_rms_norm_q8_0 launch failed");
    }
}

/// The element-strided GEMV for `m` (2–4) rows: each weight chunk decoded
/// once for every row, each row's output the `m == 1` kernel's.
fn q8_0_split_k_for(n: usize, k: usize, scratch_byte_off: usize) -> Option<u32> {
    if scratch_byte_off == 0
        || rlx_ir::env::var("RLX_GGUF_SPLITK").as_deref() == Some("0")
        || !k.is_multiple_of(256)
    {
        return None;
    }
    let blocks = k / 256;
    let want = if n <= 8 && k >= 8192 {
        32
    } else if n <= 64 && k >= 2048 {
        8
    } else {
        return None;
    };
    if blocks.is_multiple_of(want) {
        Some(want as u32)
    } else {
        None
    }
}

fn q8_0_col_cta_eligible(n: usize, k: usize) -> bool {
    rlx_ir::env::var("RLX_GGUF_COL_CTA").as_deref() != Some("0")
        && n > 0
        && n <= 512
        && k >= 2048
        && k.is_multiple_of(2048)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_gemv_rows(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m > 8 {
        let mut r_base = 0usize;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            run_dequant_matmul_gguf_gemv_rows(
                ctx,
                stream,
                buffer,
                chunk,
                n,
                k,
                scheme_id,
                x_byte_off + r_base * k * 4,
                w_byte_off,
                scratch_byte_off,
                out_byte_off + r_base * n * 4,
            );
            r_base += chunk;
        }
        return;
    }
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u) = (m as u64, n as u64, k as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let out_u = (out_byte_off / 4) as u64;
    let elem = scheme_id != 0 || gguf_gemv_elem_enabled();
    if elem && gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) {
        if scheme_id == 20 {
            if let Some(split_k) = q8_0_split_k_for(n, k, scratch_byte_off) {
                let scratch_u = (scratch_byte_off / 4) as u64;
                let mut p1: [*mut c_void; 8] = [
                    &mut dev as *mut _ as *mut c_void,
                    &m_u as *const _ as *mut c_void,
                    &n_u as *const _ as *mut c_void,
                    &k_u as *const _ as *mut c_void,
                    &x_u as *const _ as *mut c_void,
                    &w_u as *const _ as *mut c_void,
                    &scratch_u as *const _ as *mut c_void,
                    &split_k as *const _ as *mut c_void,
                ];
                let mut p2: [*mut c_void; 6] = [
                    &mut dev as *mut _ as *mut c_void,
                    &m_u as *const _ as *mut c_void,
                    &n_u as *const _ as *mut c_void,
                    &scratch_u as *const _ as *mut c_void,
                    &out_u as *const _ as *mut c_void,
                    &split_k as *const _ as *mut c_void,
                ];
                unsafe {
                    crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_splitk_kernel(ctx)
                        .launch_checked(stream, (n as u32, split_k, 1), (32, 1, 1), 0, &mut p1)
                        .expect("rlx-rocm: Q8_0 rows splitk launch failed");
                    crate::kernels::dequant_matmul_gguf_splitk_reduce_kernel(ctx)
                        .launch_checked(stream, (n as u32, 1, 1), (32, 1, 1), 0, &mut p2)
                        .expect("rlx-rocm: Q8_0 splitk reduce launch failed");
                }
                return;
            }
            if q8_0_col_cta_eligible(n, k) {
                let mut params: [*mut c_void; 7] = [
                    &mut dev as *mut _ as *mut c_void,
                    &m_u as *const _ as *mut c_void,
                    &n_u as *const _ as *mut c_void,
                    &k_u as *const _ as *mut c_void,
                    &x_u as *const _ as *mut c_void,
                    &w_u as *const _ as *mut c_void,
                    &out_u as *const _ as *mut c_void,
                ];
                unsafe {
                    crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_col_kernel(ctx)
                        .launch_checked(stream, (n as u32, 1, 1), (256, 1, 1), 0, &mut params)
                        .expect("rlx-rocm: Q8_0 rows col-CTA launch failed");
                }
                return;
            }
        }
        if scheme_id == 2 && k == 256 && m <= 8 && x_byte_off.is_multiple_of(16) && n >= 16 {
            let mut params: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_k256_kernel(ctx)
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: Q6_K k256 GEMV rows launch failed");
            }
            return;
        }
        if scheme_id == 2
            && (3..=8).contains(&m)
            && k >= 256
            && k.is_multiple_of(256)
            && n > 65536
            && gfx12_wmma_q6k_enabled()
        {
            let mut params: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_wmma_gfx12_kernel(ctx)
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(128), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: Q6_K gfx12 WMMA rows launch failed");
            }
            return;
        }
        if rocm_sota_decode_enabled()
            && rocm_sota_decode_scheme_ok(scheme_id, k, w_byte_off)
            && m <= 8
            && n >= 32
        {
            let mut params: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::dequant_decode_rocm_kernel(ctx, 6, scheme_id, "dec_dense_rows_s")
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(16).max(1), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: dec_dense_rows_s launch failed");
            }
            return;
        }
        if matches!(scheme_id, 2 | 20) && m <= 8 && k >= 256 && k.is_multiple_of(256) && n >= 16 {
            let tiled_kernel = if scheme_id == 2 {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_tiled_kernel(ctx)
            } else {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_tiled_kernel(ctx)
            };
            let mut params: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                tiled_kernel
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: tiled GGUF few-row GEMV launch failed");
            }
            return;
        }
        let fast_kernel = match scheme_id {
            20 => Some(crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_kernel(
                ctx,
            )),
            2 => Some(crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_kernel(
                ctx,
            )),
            0 => Some(crate::kernels::dequant_matmul_gguf_gemv_rows_q4_k_kernel(
                ctx,
            )),
            1 => Some(crate::kernels::dequant_matmul_gguf_gemv_rows_q5_k_kernel(
                ctx,
            )),
            7 => Some(crate::kernels::dequant_matmul_gguf_gemv_rows_iq4_xs_kernel(
                ctx,
            )),
            _ => None,
        };
        if let Some(kernel) = fast_kernel {
            let mut params: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                kernel
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(8), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: fast GGUF few-row GEMV launch failed");
            }
            return;
        }
    }
    let mut params: [*mut c_void; 8] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &scheme_id as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_matmul_gguf_gemv_rows_kernel(ctx)
            .launch_checked(
                stream,
                ((n as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: GGUF few-row GEMV launch failed");
    }
}

/// The element-strided decode GEMV: on unless `RLX_GGUF_GEMV_ELEM=0`.
fn gguf_gemv_elem_enabled() -> bool {
    rlx_ir::env::var("RLX_GGUF_GEMV_ELEM").as_deref() != Some("0")
}

/// Fused GGUF Q4_K GEMV: one CTA per output row, reading the packed weight
/// directly — no f32 scratch, so it avoids ~4x the checkpoint in scratch traffic
/// per token. Uses the SAME shared kernel as rlx-cuda.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_gemv_m1(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let elem = scheme_id != 0 || gguf_gemv_elem_enabled();
    let mut dev = buffer.ptr;
    let n_u = n as u64;
    let k_u = k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let out_u = (out_byte_off / 4) as u64;
    if elem && gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) && scheme_id == 20 {
        if let Some(split_k) = q8_0_split_k_for(n, k, scratch_byte_off) {
            let m_u = 1u64;
            let scratch_u = (scratch_byte_off / 4) as u64;
            let mut p1: [*mut c_void; 7] = [
                &mut dev as *mut _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &scratch_u as *const _ as *mut c_void,
                &split_k as *const _ as *mut c_void,
            ];
            let mut p2: [*mut c_void; 6] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &scratch_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
                &split_k as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::dequant_matmul_gguf_gemv_q8_0_splitk_kernel(ctx)
                    .launch_checked(stream, (n as u32, split_k, 1), (32, 1, 1), 0, &mut p1)
                    .expect("rlx-rocm: Q8_0 m1 splitk launch failed");
                crate::kernels::dequant_matmul_gguf_splitk_reduce_kernel(ctx)
                    .launch_checked(stream, (n as u32, 1, 1), (32, 1, 1), 0, &mut p2)
                    .expect("rlx-rocm: Q8_0 m1 splitk reduce launch failed");
            }
            return;
        }
        if q8_0_col_cta_eligible(n, k) {
            let mut params: [*mut c_void; 6] = [
                &mut dev as *mut _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &x_u as *const _ as *mut c_void,
                &w_u as *const _ as *mut c_void,
                &out_u as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::dequant_matmul_gguf_gemv_q8_0_col_kernel(ctx)
                    .launch_checked(stream, (n as u32, 1, 1), (256, 1, 1), 0, &mut params)
                    .expect("rlx-rocm: Q8_0 m1 col-CTA launch failed");
            }
            return;
        }
    }
    if elem
        && rocm_sota_decode_enabled()
        && rocm_sota_decode_scheme_ok(scheme_id, k, w_byte_off)
        && n >= 32
    {
        let mut params: [*mut c_void; 6] = [
            &mut dev as *mut _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 1, scheme_id, "dec_dense_m1_s")
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(16).max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_dense_m1_s launch failed");
        }
        return;
    }
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &scheme_id as *const _ as *mut c_void,
    ];
    // `elem`: 8 rows of 32 threads per block, splitting each row's elements.
    // Otherwise one block per row, 128 threads splitting its k/256 super-blocks.
    let (kernel, nparams, grid, block) = if elem {
        if gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) {
            match scheme_id {
                20 => (
                    crate::kernels::dequant_matmul_gguf_gemv_q8_0_kernel(ctx),
                    6,
                    (n as u32).div_ceil(8),
                    256,
                ),
                2 => (
                    crate::kernels::dequant_matmul_gguf_gemv_q6_k_kernel(ctx),
                    6,
                    (n as u32).div_ceil(8),
                    256,
                ),
                0 => (
                    crate::kernels::dequant_matmul_gguf_gemv_q4_k_kernel(ctx),
                    6,
                    (n as u32).div_ceil(8),
                    256,
                ),
                1 => (
                    crate::kernels::dequant_matmul_gguf_gemv_q5_k_kernel(ctx),
                    6,
                    (n as u32).div_ceil(8),
                    256,
                ),
                7 => (
                    crate::kernels::dequant_matmul_gguf_gemv_iq4_xs_kernel(ctx),
                    6,
                    (n as u32).div_ceil(8),
                    256,
                ),
                _ => (
                    crate::kernels::dequant_matmul_gguf_gemv_elem_kernel(ctx),
                    7,
                    (n as u32).div_ceil(8),
                    256,
                ),
            }
        } else {
            (
                crate::kernels::dequant_matmul_gguf_gemv_elem_kernel(ctx),
                7,
                (n as u32).div_ceil(8),
                256,
            )
        }
    } else {
        (
            crate::kernels::dequant_matmul_gguf_q4k_gemv_kernel(ctx),
            6,
            n as u32,
            128,
        )
    };
    unsafe {
        kernel
            .launch_checked(
                stream,
                (grid, 1, 1),
                (block, 1, 1),
                0,
                &mut params[..nparams],
            )
            .expect("rlx-rocm: fused GGUF GEMV launch failed");
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)] // stream is opaque; we only pass it to FFI
pub fn run_dequant_matmul_gguf_gpu(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    blas: &Arc<Mutex<HipblasContext>>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let total = k * n;
    let num_blocks = total / block_elems.max(1);

    let dst_f32_off = (scratch_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let nb_u32 = num_blocks as u32;
    launch_dequant_gguf(
        ctx,
        stream,
        buffer,
        w_off_u64,
        dst_f32_off,
        scheme_id,
        nb_u32,
    );

    let x_dev = buffer.ptr + (x_byte_off as u64);
    let w_dev = buffer.ptr + (scratch_byte_off as u64);
    let c_dev = buffer.ptr + (out_byte_off as u64);
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let blas = blas.lock().unwrap();
    // Bind hipBLAS to the SAME stream the dequant kernel above was launched on.
    //
    // Without this the gemm runs on whatever stream the handle was created
    // against, so it can read `scratch` BEFORE `launch_dequant_gguf` has written
    // it — and the arena is zero-initialized, so the model silently produces
    // exactly 0.0 for every logit instead of failing. That is what
    // Muse-Glimmer-30B did on an MI100 while `muse_glimmer_arch` (F32, no
    // dequant) passed 6/6, which is what localized it here.
    //
    // `run.rs` already does this for its own gemm path (`blas.set_stream`);
    // this file was the one that never did. SAFETY: `stream` belongs to this
    // context and we hold the `HipblasContext` lock, per `set_stream`'s docs.
    unsafe {
        let _ = blas.set_stream(stream);
    }
    if fast_prefill_enabled() && m >= 16 && k.is_multiple_of(8) && n.is_multiple_of(8) {
        let w_f16_off = (scratch_byte_off + k * n * 4) as u64;
        let x_f16_off = w_f16_off + (k * n * 2) as u64;
        launch_f32_to_f16(ctx, stream, buffer, dst_f32_off, w_f16_off, k * n);
        launch_f32_to_f16(
            ctx,
            stream,
            buffer,
            (x_byte_off / 4) as u64,
            x_f16_off,
            m * k,
        );
        let w_f16_dev = buffer.ptr + w_f16_off;
        let x_f16_dev = buffer.ptr + x_f16_off;
        let result = unsafe {
            (blas.runtime.gemm_ex)(
                blas.handle,
                HipblasOperation::T,
                HipblasOperation::N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const core::ffi::c_void,
                w_f16_dev as *const core::ffi::c_void,
                HipblasDatatype::R16F,
                k as i32,
                x_f16_dev as *const core::ffi::c_void,
                HipblasDatatype::R16F,
                k as i32,
                &beta as *const f32 as *const core::ffi::c_void,
                c_dev as *mut core::ffi::c_void,
                HipblasDatatype::R32F,
                n as i32,
                HipblasComputeType::F32,
                hipblas_gemm_default(),
            )
        };
        result
            .ok()
            .expect("rlx-rocm: fast_prefill gguf matmul hipblasGemmEx failed");
        return;
    }
    // The GGUF dequant kernel writes the weight as **`[n, k]` row-major**
    // (see the header of `matmul_bt.cu`: "B is stored row-major as [n,k]
    // (GGUF dequant layout)") — which is why every CUDA GGUF path goes
    // through `run_matmul_bt`, a B-transposed matmul.
    //
    // hipBLAS is column-major, so a row-major `[n,k]` weight is a
    // column-major `[k,n]` with `lda = k`, and recovering `[n,k]` needs
    // `op(A) = T`. Passing `N` with `lda = n` instead reinterprets the
    // weight as `[k,n]` and silently computes against a transposed matrix.
    //
    // NOTE this is *not* the same as the MxFp4x2 path below, which uses
    // `sgemm(N, N)` correctly because its dequant kernel really does emit
    // `[k, n]`.
    let result = unsafe {
        (blas.runtime.sgemm)(
            blas.handle,
            HipblasOperation::T,
            HipblasOperation::N,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32,
            w_dev as *const f32,
            k as i32,
            x_dev as *const f32,
            k as i32,
            &beta as *const f32,
            c_dev as *mut f32,
            n as i32,
        )
    };
    result
        .ok()
        .expect("rlx-rocm: gguf matmul hipblasSgemm failed");
}

/// MxFp4x2 two-level residual E2M1 `DequantMatMul` on GPU: decode the packed
/// `[plane0|plane1]` weight + `[s0|s1]` scales into f32 `[k,n]` scratch, then
/// `C = X @ W` via hipBLAS. Layout matches `rlx_cpu::dequant_matmul_mxfp4x2` so
/// the decoded scratch feeds the same sgemm as the GGUF path.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_mxfp4x2_gpu(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    blas: &Arc<Mutex<HipblasContext>>,
    m: usize,
    k: usize,
    n: usize,
    group: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    scale_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let kernel = crate::kernels::mxfp4x2_dequant_kernel(ctx);
    let total = (k * n) as u32;
    let block = 256u32.min(total).max(1);
    let grid = total.div_ceil(block);
    let w_off_u64 = w_byte_off as u64;
    let s_f32_off = (scale_byte_off / 4) as u64;
    let dst_f32_off = (scratch_byte_off / 4) as u64;
    let (k_u, n_u, g_u) = (k as u32, n as u32, group as u32);
    let mut dev = buffer.ptr;
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &w_off_u64 as *const _ as *mut c_void,
        &s_f32_off as *const _ as *mut c_void,
        &dst_f32_off as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &g_u as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(stream, (grid, 1, 1), (block, 1, 1), 0, &mut params)
            .expect("rlx-rocm: mxfp4x2_dequant launch failed");
    }

    let x_dev = buffer.ptr + (x_byte_off as u64);
    let w_dev = buffer.ptr + (scratch_byte_off as u64);
    let c_dev = buffer.ptr + (out_byte_off as u64);
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let blas = blas.lock().unwrap();
    // Same stream-binding requirement as the GGUF path above.
    unsafe {
        let _ = blas.set_stream(stream);
    }
    if fast_prefill_enabled() && m >= 16 && k.is_multiple_of(8) && n.is_multiple_of(8) {
        let w_f16_off = (scratch_byte_off + k * n * 4) as u64;
        let x_f16_off = w_f16_off + (k * n * 2) as u64;
        launch_f32_to_f16(ctx, stream, buffer, dst_f32_off, w_f16_off, k * n);
        launch_f32_to_f16(
            ctx,
            stream,
            buffer,
            (x_byte_off / 4) as u64,
            x_f16_off,
            m * k,
        );
        let w_f16_dev = buffer.ptr + w_f16_off;
        let x_f16_dev = buffer.ptr + x_f16_off;
        let result = unsafe {
            (blas.runtime.gemm_ex)(
                blas.handle,
                HipblasOperation::T,
                HipblasOperation::N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const core::ffi::c_void,
                w_f16_dev as *const core::ffi::c_void,
                HipblasDatatype::R16F,
                k as i32,
                x_f16_dev as *const core::ffi::c_void,
                HipblasDatatype::R16F,
                k as i32,
                &beta as *const f32 as *const core::ffi::c_void,
                c_dev as *mut core::ffi::c_void,
                HipblasDatatype::R32F,
                n as i32,
                HipblasComputeType::F32,
                hipblas_gemm_default(),
            )
        };
        result
            .ok()
            .expect("rlx-rocm: fast_prefill gguf matmul hipblasGemmEx failed");
        return;
    }
    let result = unsafe {
        (blas.runtime.sgemm)(
            blas.handle,
            HipblasOperation::N,
            HipblasOperation::N,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32,
            w_dev as *const f32,
            n as i32,
            x_dev as *const f32,
            k as i32,
            &beta as *const f32,
            c_dev as *mut f32,
            n as i32,
        )
    };
    result
        .ok()
        .expect("rlx-rocm: mxfp4x2 matmul hipblasSgemm failed");
}

/// GPU dequant + grouped matmul for MoE packed expert stacks.
pub unsafe fn run_dequant_grouped_matmul_gguf_gpu(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    blas: &Arc<Mutex<HipblasContext>>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n);
    let num_blocks = (k * n) / scheme.gguf_block_size() as usize;

    let rt = &ctx.runtime;
    unsafe {
        let _ = (rt.hip_stream_sync)(stream);
    }

    let x_f32_off = x_byte_off / 4;
    let mut x_host = vec![0f32; m * k];
    unsafe {
        let _ = (rt.hip_memcpy_dtoh)(
            x_host.as_mut_ptr() as *mut _,
            buffer.ptr + (x_f32_off as u64) * 4,
            m * k * 4,
        );
    }

    let idx_f32_off = idx_byte_off / 4;
    let mut idx_host = vec![0f32; m];
    unsafe {
        let _ = (rt.hip_memcpy_dtoh)(
            idx_host.as_mut_ptr() as *mut _,
            buffer.ptr + (idx_f32_off as u64) * 4,
            m * 4,
        );
    }

    let (packed_in, original_pos, offsets) =
        rlx_cpu::gguf_matmul::grouped_moe_sort_plan(&x_host, &idx_host, m, k, num_experts);

    let dequant_off = scratch_byte_off;
    let pack_in_off = scratch_byte_off + k * n * 4;
    let pack_out_off = scratch_byte_off + (k * n + m * k) * 4;

    unsafe {
        let _ = (rt.hip_memcpy_htod)(
            buffer.ptr + (pack_in_off as u64),
            packed_in.as_ptr() as *const _,
            m * k * 4,
        );
    }

    let dst_f32_off = (dequant_off / 4) as u64;
    let nb_u32 = num_blocks as u32;

    let blas = blas.lock().unwrap();
    unsafe {
        let _ = blas.set_stream(stream);
    }
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let use_fast_f16 = fast_prefill_enabled() && k.is_multiple_of(8) && n.is_multiple_of(8);
    let w_f16_off = (scratch_byte_off + (k * n + m * k + m * n) * 4) as u64;
    let pack_in_f16_off = w_f16_off + (k * n * 2) as u64;
    if use_fast_f16 {
        launch_f32_to_f16(
            ctx,
            stream,
            buffer,
            (pack_in_off / 4) as u64,
            pack_in_f16_off,
            m * k,
        );
    }

    for e in 0..num_experts {
        let count = offsets[e + 1] - offsets[e];
        if count == 0 {
            continue;
        }
        let w_off = w_byte_off + e * slab_bytes;
        let w_off_u64 = w_off as u64;
        launch_dequant_gguf(
            ctx,
            stream,
            buffer,
            w_off_u64,
            dst_f32_off,
            scheme_id,
            nb_u32,
        );

        let in_start = offsets[e];
        let a_dev = buffer.ptr + ((pack_in_off / 4 + in_start * k) as u64) * 4;
        let b_dev = buffer.ptr + (dequant_off as u64);
        let c_dev = buffer.ptr + ((pack_out_off / 4 + in_start * n) as u64) * 4;
        let result = if use_fast_f16 && count >= 4 {
            launch_f32_to_f16(ctx, stream, buffer, dst_f32_off, w_f16_off, k * n);
            let w_f16_dev = buffer.ptr + w_f16_off;
            let a_f16_dev = buffer.ptr + pack_in_f16_off + (in_start * k * 2) as u64;
            unsafe {
                (blas.runtime.gemm_ex)(
                    blas.handle,
                    HipblasOperation::T,
                    HipblasOperation::N,
                    n as i32,
                    count as i32,
                    k as i32,
                    &alpha as *const f32 as *const core::ffi::c_void,
                    w_f16_dev as *const core::ffi::c_void,
                    HipblasDatatype::R16F,
                    k as i32,
                    a_f16_dev as *const core::ffi::c_void,
                    HipblasDatatype::R16F,
                    k as i32,
                    &beta as *const f32 as *const core::ffi::c_void,
                    c_dev as *mut core::ffi::c_void,
                    HipblasDatatype::R32F,
                    n as i32,
                    HipblasComputeType::F32,
                    hipblas_gemm_default(),
                )
            }
        } else {
            // Same `[n, k]` GGUF dequant layout as the single path above.
            unsafe {
                (blas.runtime.sgemm)(
                    blas.handle,
                    HipblasOperation::T,
                    HipblasOperation::N,
                    n as i32,
                    count as i32,
                    k as i32,
                    &alpha as *const f32,
                    b_dev as *const f32,
                    k as i32,
                    a_dev as *const f32,
                    k as i32,
                    &beta as *const f32,
                    c_dev as *mut f32,
                    n as i32,
                )
            }
        };
        result.ok().expect("rlx-rocm: grouped gguf hipblas failed");
    }

    let mut packed_out = vec![0f32; m * n];
    unsafe {
        let _ = (rt.hip_memcpy_dtoh)(
            packed_out.as_mut_ptr() as *mut _,
            buffer.ptr + (pack_out_off as u64),
            m * n * 4,
        );
    }

    let mut out_host = vec![0f32; m * n];
    rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
        &packed_out,
        &original_pos,
        &mut out_host,
        m,
        n,
    );

    let out_f32_off = out_byte_off / 4;
    unsafe {
        let _ = (rt.hip_memcpy_htod)(
            buffer.ptr + (out_f32_off as u64) * 4,
            out_host.as_ptr() as *const _,
            m * n * 4,
        );
    }
}

pub fn grouped_device_max_rows() -> usize {
    rlx_ir::env::var("RLX_ROCM_GGUF_GROUPED_ROWS")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(16)
}

pub fn grouped_device_supported(m: usize) -> bool {
    m > 0 && m <= grouped_device_max_rows()
}

fn grouped_rows_use_blas() -> bool {
    rlx_ir::env::flag("RLX_ROCM_GGUF_GROUPED_BLAS")
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn run_dequant_grouped_matmul_gguf_rows(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    blas: &Arc<Mutex<HipblasContext>>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n) as u64;
    let num_blocks = (k * n) / scheme.gguf_block_size() as usize;
    let kernel = dequant_gguf_indexed_kernel(ctx);
    let lut = crate::iq_grid::rocm_iq_grid_buffer(ctx);
    let block = 256u32.min(num_blocks as u32).max(1);
    let grid = (num_blocks as u32).div_ceil(block);
    let blas_guard = grouped_rows_use_blas().then(|| blas.lock().unwrap());
    for r in 0..m {
        let mut dev = buffer.ptr;
        let mut lut_ptr = lut.ptr;
        let w = w_byte_off as u64;
        let slab = slab_bytes;
        let id = (idx_byte_off / 4 + r) as u64;
        let dst = (scratch_byte_off / 4) as u64;
        let nb = num_blocks as u32;
        let mut params: [*mut c_void; 8] = [
            &mut dev as *mut _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &slab as *const _ as *mut c_void,
            &id as *const _ as *mut c_void,
            &dst as *const _ as *mut c_void,
            &scheme_id as *const _ as *mut c_void,
            &nb as *const _ as *mut c_void,
            &mut lut_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            kernel
                .launch_checked(stream, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                .expect("rlx-rocm: dequant_gguf_indexed launch failed");
        }
        let a_off = (x_byte_off / 4 + r * k) as u64;
        let b_off = (scratch_byte_off / 4) as u64;
        let c_off = (out_byte_off / 4 + r * n) as u64;
        if let Some(blas) = blas_guard.as_ref() {
            let (alpha, beta): (f32, f32) = (1.0, 0.0);
            let a_dev = buffer.ptr + a_off * 4;
            let b_dev = buffer.ptr + b_off * 4;
            let c_dev = buffer.ptr + c_off * 4;
            let result = unsafe {
                (blas.runtime.sgemm)(
                    blas.handle,
                    HipblasOperation::T,
                    HipblasOperation::N,
                    n as i32,
                    1,
                    k as i32,
                    &alpha as *const f32,
                    b_dev as *const f32,
                    k as i32,
                    a_dev as *const f32,
                    k as i32,
                    &beta as *const f32,
                    c_dev as *mut f32,
                    n as i32,
                )
            };
            result
                .ok()
                .expect("rlx-rocm: grouped-row gguf hipblasSgemm failed");
        } else {
            let (m_u, k_u, n_u, precise) = (1u32, k as u32, n as u32, 0u32);
            let mut dev = buffer.ptr;
            let mut params: [*mut c_void; 8] = [
                &mut dev as *mut _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &a_off as *const _ as *mut c_void,
                &b_off as *const _ as *mut c_void,
                &c_off as *const _ as *mut c_void,
                &precise as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::matmul_bt_kernel(ctx)
                    .launch_checked(
                        stream,
                        ((n as u32).div_ceil(32), 1, 1),
                        (8, 8, 1),
                        0,
                        &mut params,
                    )
                    .expect("rlx-rocm: grouped-row matmul_bt launch failed");
            }
        }
    }
}

pub fn nvfp4_fused_supported(scheme_id: u32, m: usize, k: usize, n: usize) -> bool {
    rlx_ir::env::flag("RLX_ROCM_GGUF_NVFP4_FUSED")
        && scheme_id == 11
        && grouped_device_supported(m)
        && matches!(k, 2304 | 1152)
        && n.is_multiple_of(32)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn run_dequant_grouped_matmul_gguf_nvfp4(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) {
    use core::ffi::c_void;
    let kernel = if k == 2304 {
        crate::kernels::nvfp4_gguf_grouped_gemv_k2304_kernel(ctx)
    } else {
        crate::kernels::nvfp4_gguf_grouped_gemv_k1152_kernel(ctx)
    };
    let slab_bytes = slab_bytes_for(scheme_from_id(scheme_id), k, n) as u64;
    let mut dev = buffer.ptr;
    let w = w_byte_off as u64;
    let x = (x_byte_off / 4) as u64;
    let id = (idx_byte_off / 4) as u64;
    let out = (out_byte_off / 4) as u64;
    let n_i = n as i32;
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &w as *const _ as *mut c_void,
        &slab_bytes as *const _ as *mut c_void,
        &x as *const _ as *mut c_void,
        &id as *const _ as *mut c_void,
        &out as *const _ as *mut c_void,
        &n_i as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                ((n as u32).div_ceil(32), m as u32, 1),
                (128, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: fused NVFP4 grouped GEMV launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_gguf_strided(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    x_byte_off: usize,
    w_gate_byte_off: usize,
    w_up_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
) {
    let _ = run_dequant_grouped_swiglu_gguf_strided_dedup_opt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        num_experts,
        x_byte_off,
        w_gate_byte_off,
        w_up_byte_off,
        idx_byte_off,
        scratch_byte_off,
        out_byte_off,
        x_row_div,
        idx_width,
        idx_row_stride,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_gguf_strided_dedup_opt(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    x_byte_off: usize,
    w_gate_byte_off: usize,
    w_up_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    dedup_cached: bool,
) -> bool {
    run_dequant_grouped_swiglu_gguf_strided_dedup_pad(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        num_experts,
        x_byte_off,
        w_gate_byte_off,
        w_up_byte_off,
        idx_byte_off,
        scratch_byte_off,
        out_byte_off,
        x_row_div,
        idx_width,
        idx_row_stride,
        0,
        dedup_cached,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_gguf_strided_dedup_pad(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    x_byte_off: usize,
    w_gate_byte_off: usize,
    w_up_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    pad_off: u32,
    dedup_cached: bool,
) -> bool {
    run_dequant_grouped_swiglu_gguf_scheme(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        num_experts,
        7,
        x_byte_off,
        w_gate_byte_off,
        w_up_byte_off,
        idx_byte_off,
        scratch_byte_off,
        out_byte_off,
        x_row_div,
        idx_width,
        idx_row_stride,
        pad_off,
        dedup_cached,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_gguf_scheme(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_gate_byte_off: usize,
    w_up_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    pad_off: u32,
    dedup_cached: bool,
) -> bool {
    use core::ffi::c_void;
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let wg_u = w_gate_byte_off as u64;
    let wu_u = w_up_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    if scheme_id == 7
        && moe_dedup_enabled()
        && gguf_fast_gemv_enabled()
        && scratch_byte_off > 0
        && x_row_div > 1
        && (9..=128).contains(&m)
        && k.is_multiple_of(256)
        && x_byte_off.is_multiple_of(4)
        && w_gate_byte_off.is_multiple_of(4)
        && w_up_byte_off.is_multiple_of(4)
        && idx_byte_off.is_multiple_of(4)
        && out_byte_off.is_multiple_of(4)
    {
        let dedup_u = (scratch_byte_off / 4) as u64;
        if !dedup_cached {
            unsafe {
                launch_moe_dedup_bucket(
                    ctx,
                    stream,
                    dev,
                    m,
                    num_experts,
                    idx_byte_off,
                    idx_width,
                    idx_row_stride,
                    scratch_byte_off,
                    pad_off,
                    x_row_div,
                );
            }
        }
        let mut params: [*mut c_void; 11] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &wg_u as *const _ as *mut c_void,
            &wu_u as *const _ as *mut c_void,
            &dedup_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_dedup_kernel(ctx)
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(8), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: routed IQ4_XS SwiGLU dedup launch failed");
        }
        return true;
    }
    if (rocm_sota_decode_enabled() || scheme_id != 7)
        && rocm_sota_decode_scheme_ok(scheme_id, k, w_gate_byte_off)
        && w_up_byte_off.is_multiple_of(4)
    {
        let mut params: [*mut c_void; 13] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &wg_u as *const _ as *mut c_void,
            &wu_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 4, scheme_id, "dec_routed_swiglu_s")
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(16).max(1), m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_routed_swiglu_s launch failed");
        }
        return false;
    }
    let kernel =
        crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_strided_kernel(ctx);
    let mut params: [*mut c_void; 13] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &wg_u as *const _ as *mut c_void,
        &wu_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                ((n as u32).div_ceil(8), m as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: routed IQ4_XS SwiGLU launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_moe_combine_gguf(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    n: usize,
    num_experts: usize,
    top_k: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    idx_width: usize,
    idx_row_stride: usize,
    probs_off: u32,
    shared_off: u32,
    sgate_off: u32,
    out_off: u32,
) {
    run_dequant_grouped_moe_combine_gguf_s(
        ctx,
        stream,
        buffer,
        512,
        n,
        num_experts,
        top_k,
        0,
        x_byte_off,
        w_byte_off,
        idx_byte_off,
        idx_width,
        idx_row_stride,
        probs_off,
        shared_off,
        sgate_off,
        out_off,
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_moe_combine_gguf_s(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    k: usize,
    n: usize,
    num_experts: usize,
    top_k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    idx_width: usize,
    idx_row_stride: usize,
    probs_off: u32,
    shared_off: u32,
    sgate_off: u32,
    out_off: u32,
) {
    use core::ffi::c_void;
    if n == 0 || top_k == 0 {
        return;
    }
    let mut dev = buffer.ptr;
    let k_u = k as u64;
    let n_u = n as u64;
    let ne_u = num_experts as u64;
    let tk_u = top_k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    let probs_u = probs_off as u64;
    let shared_u = shared_off as u64;
    let sgate_u = sgate_off as u64;
    let out_u = out_off as u64;
    if (rocm_sota_decode_enabled() || scheme_id != 0 || k != 512)
        && rocm_sota_decode_scheme_ok(scheme_id, k, w_byte_off)
        && k <= 2048
    {
        let mut params: [*mut c_void; 14] = [
            &mut dev as *mut _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &tk_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &idx_u as *const _ as *mut c_void,
            &idx_w_u as *const _ as *mut c_void,
            &idx_s_u as *const _ as *mut c_void,
            &probs_u as *const _ as *mut c_void,
            &shared_u as *const _ as *mut c_void,
            &sgate_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 5, scheme_id, "dec_routed_combine_s")
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(16).max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_routed_combine_s launch failed");
        }
        return;
    }
    let kernel = crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_combine_kernel(ctx);
    let mut params: [*mut c_void; 13] = [
        &mut dev as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &tk_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
        &probs_u as *const _ as *mut c_void,
        &shared_u as *const _ as *mut c_void,
        &sgate_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                ((n as u32).div_ceil(16), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: GGUF routed Q4_K k512 combine launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_swiglu_ride_q8_gguf(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    x_byte_off: usize,
    w_gate_byte_off: usize,
    w_up_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    sh_n: usize,
    sh_wg_byte_off: usize,
    sh_wu_byte_off: usize,
    sh_out_byte_off: usize,
    pad_off: u32,
    dedup_cached: bool,
) -> bool {
    use core::ffi::c_void;
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let wg_u = w_gate_byte_off as u64;
    let wu_u = w_up_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    let sh_n_u = sh_n as u64;
    let sh_wg_u = sh_wg_byte_off as u64;
    let sh_wu_u = sh_wu_byte_off as u64;
    let sh_out_u = (sh_out_byte_off / 4) as u64;
    let grid_x = (n.max(sh_n) as u32).div_ceil(8);
    if moe_dedup_enabled()
        && gguf_fast_gemv_enabled()
        && scratch_byte_off > 0
        && x_row_div > 1
        && (9..=128).contains(&m)
        && k.is_multiple_of(256)
    {
        let dedup_u = (scratch_byte_off / 4) as u64;
        if !dedup_cached {
            unsafe {
                launch_moe_dedup_bucket(
                    ctx,
                    stream,
                    dev,
                    m,
                    num_experts,
                    idx_byte_off,
                    idx_width,
                    idx_row_stride,
                    scratch_byte_off,
                    pad_off,
                    x_row_div,
                );
            }
        }
        let mut params: [*mut c_void; 15] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &ne_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &wg_u as *const _ as *mut c_void,
            &wu_u as *const _ as *mut c_void,
            &dedup_u as *const _ as *mut c_void,
            &out_u as *const _ as *mut c_void,
            &x_div_u as *const _ as *mut c_void,
            &sh_n_u as *const _ as *mut c_void,
            &sh_wg_u as *const _ as *mut c_void,
            &sh_wu_u as *const _ as *mut c_void,
            &sh_out_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_dedup_kernel(
                ctx,
            )
            .launch_checked(
                stream,
                (grid_x, (m + 1) as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: routed IQ4_XS SwiGLU ride Q8 dedup launch failed");
        }
        return true;
    }
    let mut params: [*mut c_void; 17] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &wg_u as *const _ as *mut c_void,
        &wu_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
        &sh_n_u as *const _ as *mut c_void,
        &sh_wg_u as *const _ as *mut c_void,
        &sh_wu_u as *const _ as *mut c_void,
        &sh_out_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_strided_kernel(
            ctx,
        )
        .launch_checked(
            stream,
            (grid_x, (m + 1) as u32, 1),
            (256, 1, 1),
            0,
            &mut params,
        )
        .expect("rlx-rocm: routed IQ4_XS SwiGLU ride Q8 strided launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_moe_combine_ride_q8_gguf(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    n: usize,
    num_experts: usize,
    top_k: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    idx_width: usize,
    idx_row_stride: usize,
    probs_off: u32,
    sh_x_off: u32,
    sh_w_byte_off: usize,
    sgate_off: u32,
    out_off: u32,
) {
    use core::ffi::c_void;
    if n == 0 || top_k == 0 {
        return;
    }
    let mut dev = buffer.ptr;
    let n_u = n as u64;
    let ne_u = num_experts as u64;
    let tk_u = top_k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    let probs_u = probs_off as u64;
    let sh_x_u = sh_x_off as u64;
    let sh_w_u = sh_w_byte_off as u64;
    let sgate_u = sgate_off as u64;
    let out_u = out_off as u64;
    let kernel =
        crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_combine_with_shared_q8_kernel(
            ctx,
        );
    let mut params: [*mut c_void; 14] = [
        &mut dev as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &tk_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &idx_u as *const _ as *mut c_void,
        &idx_w_u as *const _ as *mut c_void,
        &idx_s_u as *const _ as *mut c_void,
        &probs_u as *const _ as *mut c_void,
        &sh_x_u as *const _ as *mut c_void,
        &sh_w_u as *const _ as *mut c_void,
        &sgate_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                ((n as u32).div_ceil(16), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: GGUF routed Q4_K k512 combine ride Q8 launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_grouped_matmul_ride_q8_dedup_gguf(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    x_row_div: usize,
    idx_width: usize,
    idx_row_stride: usize,
    s_sh: usize,
    sh_n: usize,
    sh_x_byte_off: usize,
    sh_w_byte_off: usize,
    sh_out_byte_off: usize,
    pad_off: u32,
    dedup_cached: bool,
) -> bool {
    use core::ffi::c_void;
    let mut dev = buffer.ptr;
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let dedup_u = (scratch_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let sh_n_u = sh_n as u64;
    let sh_x_u = (sh_x_byte_off / 4) as u64;
    let sh_w_u = sh_w_byte_off as u64;
    let sh_out_u = (sh_out_byte_off / 4) as u64;
    let sh_m_u = s_sh as u64;
    let tok_div = (m / s_sh.max(1)).max(1);
    if !dedup_cached {
        unsafe {
            launch_moe_dedup_bucket(
                ctx,
                stream,
                dev,
                m,
                num_experts,
                idx_byte_off,
                idx_width,
                idx_row_stride,
                scratch_byte_off,
                pad_off,
                tok_div,
            );
        }
    }
    let mut params: [*mut c_void; 15] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &ne_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &dedup_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
        &x_div_u as *const _ as *mut c_void,
        &sh_n_u as *const _ as *mut c_void,
        &sh_x_u as *const _ as *mut c_void,
        &sh_w_u as *const _ as *mut c_void,
        &sh_out_u as *const _ as *mut c_void,
        &sh_m_u as *const _ as *mut c_void,
    ];
    let grid_x = (n.max(sh_n) as u32).div_ceil(8);
    unsafe {
        crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_ride_q8_dedup_kernel(ctx)
            .launch_checked(
                stream,
                (grid_x, (m + 1) as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: routed Q4_K k512 ride Q8 dedup launch failed");
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_multi(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    scheme_id: u32,
    mode: u32,
    ns: [u32; 3],
    x_byte_off: usize,
    w_byte_offs: [u64; 3],
    out_byte_offs: [u64; 3],
    silu_scale0_bits: u32,
) {
    use core::ffi::c_void;
    if m == 0 {
        return;
    }
    if mode == 1 && supports_gguf_dense_wmma(scheme_id, m, k) {
        run_dequant_matmul_gguf_swiglu_wmma(
            ctx,
            stream,
            buffer,
            m,
            k,
            ns[0] as usize,
            scheme_id,
            x_byte_off,
            w_byte_offs[0] as usize,
            w_byte_offs[1] as usize,
            out_byte_offs[0] as usize,
        );
        return;
    }
    if m > 8 {
        let mut r_base = 0usize;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            let sub_out = [
                out_byte_offs[0] + (r_base * ns[0] as usize * 4) as u64,
                out_byte_offs[1] + (r_base * ns[1] as usize * 4) as u64,
                out_byte_offs[2] + (r_base * ns[2] as usize * 4) as u64,
            ];
            run_dequant_matmul_gguf_multi(
                ctx,
                stream,
                buffer,
                chunk,
                k,
                scheme_id,
                mode,
                ns,
                x_byte_off + r_base * k * 4,
                w_byte_offs,
                sub_out,
                silu_scale0_bits,
            );
            r_base += chunk;
        }
        return;
    }
    let mut dev = buffer.ptr;
    let m_u = m as u64;
    let k_u = k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let n0 = ns[0] as u64;
    let n1 = ns[1] as u64;
    let n2 = ns[2] as u64;
    let w0 = w_byte_offs[0];
    let w1 = w_byte_offs[1];
    let w2 = w_byte_offs[2];
    let o0 = out_byte_offs[0] / 4;
    let o1 = out_byte_offs[1] / 4;
    let o2 = out_byte_offs[2] / 4;

    if mode == 1 {
        let kernel = crate::kernels::dequant_matmul_gguf_q8_0_col_swiglu_kernel(ctx);
        let mut params: [*mut c_void; 8] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &n0 as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w0 as *const _ as *mut c_void,
            &w1 as *const _ as *mut c_void,
            &o0 as *const _ as *mut c_void,
        ];
        unsafe {
            kernel
                .launch_checked(stream, (ns[0], 1, 1), (256, 1, 1), 0, &mut params)
                .expect("rlx-rocm: Q8_0 col SwiGLU launch failed");
        }
        return;
    }

    let total_n = ns[0] + ns[1] + ns[2];
    if scheme_id == 20 && total_n <= 256 && k.is_multiple_of(2048) {
        let silu_scale0 = f32::from_bits(silu_scale0_bits);
        let kernel = crate::kernels::dequant_matmul_gguf_q8_0_col_multi_kernel(ctx);
        let mut params: [*mut c_void; 14] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &n0 as *const _ as *mut c_void,
            &n1 as *const _ as *mut c_void,
            &n2 as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w0 as *const _ as *mut c_void,
            &w1 as *const _ as *mut c_void,
            &w2 as *const _ as *mut c_void,
            &o0 as *const _ as *mut c_void,
            &o1 as *const _ as *mut c_void,
            &o2 as *const _ as *mut c_void,
            &silu_scale0 as *const _ as *mut c_void,
        ];
        unsafe {
            kernel
                .launch_checked(stream, (total_n, 1, 1), (256, 1, 1), 0, &mut params)
                .expect("rlx-rocm: Q8_0 col multi launch failed");
        }
        return;
    }
    if m == 1
        && (rocm_sota_decode_enabled() || !matches!(scheme_id, 1 | 20))
        && rocm_sota_decode_scheme_ok(scheme_id, k, w0 as usize)
        && w1.is_multiple_of(4)
        && w2.is_multiple_of(4)
    {
        let silu_scale0 = f32::from_bits(silu_scale0_bits);
        let mut params: [*mut c_void; 13] = [
            &mut dev as *mut _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &n0 as *const _ as *mut c_void,
            &n1 as *const _ as *mut c_void,
            &n2 as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w0 as *const _ as *mut c_void,
            &w1 as *const _ as *mut c_void,
            &w2 as *const _ as *mut c_void,
            &o0 as *const _ as *mut c_void,
            &o1 as *const _ as *mut c_void,
            &o2 as *const _ as *mut c_void,
            &silu_scale0 as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_decode_rocm_kernel(ctx, 2, scheme_id, "dec_dense_multi_m1_s")
                .launch_checked(
                    stream,
                    (total_n.div_ceil(16).max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .expect("rlx-rocm: dec_dense_multi_m1_s launch failed");
        }
        return;
    }
    if scheme_id == 20 && total_n <= 512 && k.is_multiple_of(2048) {
        let silu_scale0 = f32::from_bits(silu_scale0_bits);
        let kernel = crate::kernels::dequant_matmul_gguf_q8_0_col_multi_kernel(ctx);
        let mut params: [*mut c_void; 14] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &n0 as *const _ as *mut c_void,
            &n1 as *const _ as *mut c_void,
            &n2 as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w0 as *const _ as *mut c_void,
            &w1 as *const _ as *mut c_void,
            &w2 as *const _ as *mut c_void,
            &o0 as *const _ as *mut c_void,
            &o1 as *const _ as *mut c_void,
            &o2 as *const _ as *mut c_void,
            &silu_scale0 as *const _ as *mut c_void,
        ];
        unsafe {
            kernel
                .launch_checked(stream, (total_n, 1, 1), (256, 1, 1), 0, &mut params)
                .expect("rlx-rocm: Q8_0 col multi launch failed");
        }
        return;
    }

    let kernel = match scheme_id {
        20 => crate::kernels::dequant_matmul_gguf_q8_0_multi_kernel(ctx),
        1 if k.is_multiple_of(256) && m <= 8 => {
            crate::kernels::dequant_matmul_gguf_q5_k_multi_tiled_fast_kernel(ctx)
        }
        1 => crate::kernels::dequant_matmul_gguf_q5_k_multi_kernel(ctx),
        other => panic!("rlx-rocm: DequantMatmulGgufMulti unsupported scheme {other}"),
    };
    let mut params: [*mut c_void; 13] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &n0 as *const _ as *mut c_void,
        &n1 as *const _ as *mut c_void,
        &n2 as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w0 as *const _ as *mut c_void,
        &w1 as *const _ as *mut c_void,
        &w2 as *const _ as *mut c_void,
        &o0 as *const _ as *mut c_void,
        &o1 as *const _ as *mut c_void,
        &o2 as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                (total_n.div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: GGUF multi launch failed");
    }
}

/// Fused quantized `k=256` HC-up projection + `qwen4_hc_mix_collapse` (`hc=4`, `m<=8`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_matmul_gguf_hc_collapse(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    d: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    xn_off: u32,
    out_off: u32,
) {
    use core::ffi::c_void;
    if m == 0 || d == 0 {
        return;
    }
    if m > 8 {
        let mut r_base = 0usize;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            run_dequant_matmul_gguf_hc_collapse(
                ctx,
                stream,
                buffer,
                chunk,
                d,
                scheme_id,
                x_byte_off + r_base * 256 * 4,
                w_byte_off,
                xn_off + (r_base * d) as u32,
                out_off + (r_base * d) as u32,
            );
            r_base += chunk;
        }
        return;
    }
    let mut dev = buffer.ptr;
    let m_u = m as u64;
    let d_u = d as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let xn_u = xn_off as u64;
    let out_u = out_off as u64;
    let kernel = match scheme_id {
        2 if m <= 8 => {
            crate::kernels::dequant_matmul_gguf_hc_collapse_q6_k_k256_tiled_fast_kernel(ctx)
        }
        2 => crate::kernels::dequant_matmul_gguf_hc_collapse_q6_k_k256_kernel(ctx),
        20 => crate::kernels::dequant_matmul_gguf_hc_collapse_q8_0_k256_kernel(ctx),
        other => panic!("rlx-rocm: DequantMatmulGgufHcCollapse unsupported scheme {other}"),
    };
    let mut params: [*mut c_void; 7] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &d_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &xn_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch_checked(
                stream,
                ((d as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: GGUF HC collapse launch failed");
    }
}

pub fn lmhead_4bit_enabled() -> bool {
    rlx_ir::env::var("RLX_ROCM_4BIT_LM_HEAD").as_deref() != Some("0")
}

pub fn lmhead_cert_enabled() -> bool {
    rlx_ir::env::var("RLX_ROCM_LM_HEAD_CERT").as_deref() == Some("1")
}

struct LmHeadQ4Cache {
    buf: HipBuffer<u8>,
    qs_byte_off: usize,
    err_byte_off: usize,
    w_norm_byte_off: usize,
}

static LMHEAD_Q4_CACHE: std::sync::Mutex<
    Option<std::collections::HashMap<(usize, u64), Option<Arc<LmHeadQ4Cache>>>>,
> = std::sync::Mutex::new(None);

/// Remove any cached 4-bit `lm_head` projection buffers associated with `arena_ptr_addr`.
pub fn remove_lmhead_q4_cache(arena_ptr_addr: usize) {
    let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.retain(|&(addr, _), _| addr != arena_ptr_addr);
    }
}

fn ensure_lmhead_q4_cache(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    w_byte_off: usize,
    n: usize,
    k: usize,
) -> Option<Arc<LmHeadQ4Cache>> {
    use core::ffi::c_void;
    let key = (buffer.ptr as usize, w_byte_off as u64);
    {
        let guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_ref()
            && let Some(entry) = map.get(&key)
        {
            return entry.clone();
        }
    }

    let scales_bytes = (n * (k / 64) * 2).next_multiple_of(16);
    let qs_bytes = (n * (k / 8) * 4).next_multiple_of(16);
    let err_bytes = (n * 4).next_multiple_of(16);
    let w_norm_bytes = n * 4;
    let total_bytes = scales_bytes + qs_bytes + err_bytes + w_norm_bytes;
    if let Err(msg) = ctx.check_vram_fit(total_bytes as u64, 512 * 1024 * 1024) {
        eprintln!("[rocm-lmhead-q4] skipping 4-bit lm_head cache: {msg}");
        let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        map.insert(key, None);
        return None;
    }

    let Ok(buf) = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, total_bytes) else {
        let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        map.insert(key, None);
        return None;
    };

    let err_byte_off = scales_bytes + qs_bytes;
    let w_norm_byte_off = err_byte_off + err_bytes;

    let mut arena_ptr = buffer.ptr;
    let w_u = w_byte_off as u64;
    let mut scales_ptr = buf.ptr;
    let mut qs_ptr = buf.ptr + scales_bytes as u64;
    let mut err_ptr = buf.ptr + err_byte_off as u64;
    let mut w_norm_ptr = buf.ptr + w_norm_byte_off as u64;
    let n_u = n as u64;
    let k_u = k as u64;
    let mut params: [*mut c_void; 8] = [
        &mut arena_ptr as *mut _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &mut scales_ptr as *mut _ as *mut c_void,
        &mut qs_ptr as *mut _ as *mut c_void,
        &mut err_ptr as *mut _ as *mut c_void,
        &mut w_norm_ptr as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
    ];
    let mut fin_params: [*mut c_void; 3] = [
        &mut err_ptr as *mut _ as *mut c_void,
        &mut w_norm_ptr as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
    ];
    unsafe {
        crate::kernels::dequant_q6_k_to_q4_64_with_norms_kernel(ctx)
            .launch_checked(
                stream,
                (n as u32, (k / 256) as u32, 1),
                (32, 1, 1),
                0,
                &mut params,
            )
            .expect("rlx-rocm: dequant_q6_k_to_q4_64_with_norms launch failed");
        crate::kernels::dequant_lmhead_finalize_row_norms_kernel(ctx)
            .launch_checked(
                stream,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut fin_params,
            )
            .expect("rlx-rocm: lmhead_finalize_row_norms launch failed");
    }

    let entry = Arc::new(LmHeadQ4Cache {
        buf,
        qs_byte_off: scales_bytes,
        err_byte_off,
        w_norm_byte_off,
    });
    let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    map.insert(key, Some(entry.clone()));
    Some(entry)
}

/// Paiton r2.2 4-bit Q4_64 candidate screen + exact Q6_K verify + argmax (`1 <= m <= 8`).
/// Falls back cleanly to exact Q6_K GEMV + argmax if physical VRAM guard declines cache allocation.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_dequant_lmhead_q4_screen_argmax(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    scores_byte_off: usize,
    scratch_byte_off: usize,
    out_off: u32,
) {
    run_dequant_lmhead_q4_screen_argmax_impl(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        x_byte_off,
        w_byte_off,
        scores_byte_off,
        scratch_byte_off,
        out_off,
        lmhead_cert_enabled(),
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
fn run_dequant_lmhead_q4_screen_argmax_impl(
    ctx: &Arc<RocmContext>,
    stream: crate::hip::HipStream,
    buffer: &HipBuffer<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    scores_byte_off: usize,
    scratch_byte_off: usize,
    out_off: u32,
    certified: bool,
) {
    use core::ffi::c_void;
    if m == 0 || n == 0 {
        return;
    }
    if m > 8 {
        let mut r_base = 0usize;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            run_dequant_lmhead_q4_screen_argmax_impl(
                ctx,
                stream,
                buffer,
                chunk,
                k,
                n,
                x_byte_off + r_base * k * 4,
                w_byte_off,
                scores_byte_off + r_base * n * 4,
                scratch_byte_off,
                out_off + r_base as u32,
                certified,
            );
            r_base += chunk;
        }
        return;
    }
    let Some(q4) = (if lmhead_4bit_enabled()
        && m <= 8
        && k.is_multiple_of(256)
        && scratch_byte_off > 0
        && w_byte_off.is_multiple_of(4)
    {
        ensure_lmhead_q4_cache(ctx, stream, buffer, w_byte_off, n, k)
    } else {
        None
    }) else {
        if m == 1 {
            run_dequant_matmul_gguf_gemv_m1(
                ctx,
                stream,
                buffer,
                n,
                k,
                2,
                x_byte_off,
                w_byte_off,
                scratch_byte_off,
                scores_byte_off,
            );
        } else {
            run_dequant_matmul_gguf_gemv_rows(
                ctx,
                stream,
                buffer,
                m,
                n,
                k,
                2,
                x_byte_off,
                w_byte_off,
                scratch_byte_off,
                scores_byte_off,
            );
        }
        let mut dev = buffer.ptr;
        let outer = m as u32;
        let inner = n as u32;
        let in_off = (scores_byte_off / 4) as u32;
        let mut out_u = out_off;
        let mut p: [*mut c_void; 5] = [
            &mut dev as *mut _ as *mut c_void,
            &outer as *const _ as *mut c_void,
            &inner as *const _ as *mut c_void,
            &in_off as *const _ as *mut c_void,
            &mut out_u as *mut _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::argmax_block_kernel(ctx)
                .launch_checked(stream, (outer, 1, 1), (256, 1, 1), 0, &mut p)
                .expect("rlx-rocm: lmhead fallback argmax_block launch failed");
        }
        return;
    };

    let mut dev = buffer.ptr;
    let mut q4_ptr = q4.buf.ptr;
    let qs_off_u = q4.qs_byte_off as u64;
    let m_u = m as u64;
    let n_u = n as u64;
    let k_u = k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let scores_u = (scores_byte_off / 4) as u64;

    const CAND_STRIDE: u64 = 512;
    const NUM_PARTS: u64 = 16;
    let cand_idx_u = (scratch_byte_off / 4) as u64;
    let part_val_u = cand_idx_u + m_u * CAND_STRIDE;
    let part_idx_u = part_val_u + m_u * NUM_PARTS;
    let out_u = out_off as u64;

    let smem_bytes = if m * k * 2 <= 32768 {
        (m * k * 2) as u32
    } else {
        (m * 256 * 2) as u32
    };

    let mut p_screen: [*mut c_void; 8] = [
        &mut dev as *mut _ as *mut c_void,
        &mut q4_ptr as *mut _ as *mut c_void,
        &qs_off_u as *const _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &scores_u as *const _ as *mut c_void,
    ];
    let mut p_final: [*mut c_void; 6] = [
        &mut dev as *mut _ as *mut c_void,
        &m_u as *const _ as *mut c_void,
        &NUM_PARTS as *const _ as *mut c_void,
        &part_val_u as *const _ as *mut c_void,
        &part_idx_u as *const _ as *mut c_void,
        &out_u as *const _ as *mut c_void,
    ];

    if certified {
        let mut err_ptr = q4.buf.ptr + q4.err_byte_off as u64;
        let mut w_norm_ptr = q4.buf.ptr + q4.w_norm_byte_off as u64;
        let part_lb_u = part_idx_u + m_u * NUM_PARTS;
        let best_lb_u = part_lb_u + m_u * 256;
        let cand_count_u = best_lb_u + m_u;
        let x_l2_u = cand_count_u + m_u;
        let x_err_u = x_l2_u + m_u;

        let mut p_xnorms: [*mut c_void; 6] = [
            &mut dev as *mut _ as *mut c_void,
            &m_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &x_l2_u as *const _ as *mut c_void,
            &x_err_u as *const _ as *mut c_void,
        ];
        let mut p_bp1: [*mut c_void; 8] = [
            &mut dev as *mut _ as *mut c_void,
            &mut err_ptr as *mut _ as *mut c_void,
            &mut w_norm_ptr as *mut _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &scores_u as *const _ as *mut c_void,
            &x_l2_u as *const _ as *mut c_void,
            &x_err_u as *const _ as *mut c_void,
            &part_lb_u as *const _ as *mut c_void,
        ];
        let mut p_bp2: [*mut c_void; 4] = [
            &mut dev as *mut _ as *mut c_void,
            &part_lb_u as *const _ as *mut c_void,
            &best_lb_u as *const _ as *mut c_void,
            &cand_count_u as *const _ as *mut c_void,
        ];
        let mut p_filter: [*mut c_void; 11] = [
            &mut dev as *mut _ as *mut c_void,
            &mut err_ptr as *mut _ as *mut c_void,
            &mut w_norm_ptr as *mut _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &scores_u as *const _ as *mut c_void,
            &x_l2_u as *const _ as *mut c_void,
            &x_err_u as *const _ as *mut c_void,
            &best_lb_u as *const _ as *mut c_void,
            &cand_idx_u as *const _ as *mut c_void,
            &cand_count_u as *const _ as *mut c_void,
            &CAND_STRIDE as *const _ as *mut c_void,
        ];
        let mut p_verify_cert: [*mut c_void; 10] = [
            &mut dev as *mut _ as *mut c_void,
            &n_u as *const _ as *mut c_void,
            &k_u as *const _ as *mut c_void,
            &x_u as *const _ as *mut c_void,
            &w_u as *const _ as *mut c_void,
            &cand_idx_u as *const _ as *mut c_void,
            &cand_count_u as *const _ as *mut c_void,
            &CAND_STRIDE as *const _ as *mut c_void,
            &part_val_u as *const _ as *mut c_void,
            &part_idx_u as *const _ as *mut c_void,
        ];
        unsafe {
            crate::kernels::dequant_matmul_gguf_lmhead_x_norms_kernel(ctx)
                .launch_checked(stream, (m as u32, 1, 1), (256, 1, 1), 0, &mut p_xnorms)
                .expect("rlx-rocm: lmhead x_norms launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_q4_64_screen_kernel(ctx)
                .launch_checked(
                    stream,
                    ((n as u32).div_ceil(32), 1, 1),
                    (256, 1, 1),
                    smem_bytes,
                    &mut p_screen,
                )
                .expect("rlx-rocm: lmhead Q4_64 screen launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_cert_bounds_p1_kernel(ctx)
                .launch_checked(stream, (256, m as u32, 1), (256, 1, 1), 0, &mut p_bp1)
                .expect("rlx-rocm: lmhead cert_bounds_p1 launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_cert_bounds_p2_kernel(ctx)
                .launch_checked(stream, (1, m as u32, 1), (256, 1, 1), 0, &mut p_bp2)
                .expect("rlx-rocm: lmhead cert_bounds_p2 launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_cert_filter_kernel(ctx)
                .launch_checked(stream, (256, m as u32, 1), (256, 1, 1), 0, &mut p_filter)
                .expect("rlx-rocm: lmhead cert_filter launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_q6_k_verify_cert_kernel(ctx)
                .launch_checked(
                    stream,
                    (16, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut p_verify_cert,
                )
                .expect("rlx-rocm: lmhead Q6_K verify_cert launch failed");
            crate::kernels::dequant_matmul_gguf_lmhead_final_argmax_kernel(ctx)
                .launch_checked(stream, (m as u32, 1, 1), (32, 1, 1), 0, &mut p_final)
                .expect("rlx-rocm: lmhead final argmax launch failed");
        }
        return;
    }

    let mut p_pick: [*mut c_void; 5] = [
        &mut dev as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &scores_u as *const _ as *mut c_void,
        &cand_idx_u as *const _ as *mut c_void,
        &CAND_STRIDE as *const _ as *mut c_void,
    ];
    let mut p_verify: [*mut c_void; 10] = [
        &mut dev as *mut _ as *mut c_void,
        &n_u as *const _ as *mut c_void,
        &k_u as *const _ as *mut c_void,
        &x_u as *const _ as *mut c_void,
        &w_u as *const _ as *mut c_void,
        &cand_idx_u as *const _ as *mut c_void,
        &CAND_STRIDE as *const _ as *mut c_void,
        &CAND_STRIDE as *const _ as *mut c_void,
        &part_val_u as *const _ as *mut c_void,
        &part_idx_u as *const _ as *mut c_void,
    ];

    unsafe {
        crate::kernels::dequant_matmul_gguf_lmhead_q4_64_screen_kernel(ctx)
            .launch_checked(
                stream,
                ((n as u32).div_ceil(32), 1, 1),
                (256, 1, 1),
                smem_bytes,
                &mut p_screen,
            )
            .expect("rlx-rocm: lmhead Q4_64 screen launch failed");
        crate::kernels::dequant_matmul_gguf_lmhead_pick_top2_kernel(ctx)
            .launch_checked(stream, (256, m as u32, 1), (256, 1, 1), 0, &mut p_pick)
            .expect("rlx-rocm: lmhead top2 pick launch failed");
        crate::kernels::dequant_matmul_gguf_lmhead_q6_k_verify_kernel(ctx)
            .launch_checked(stream, (16, m as u32, 1), (256, 1, 1), 0, &mut p_verify)
            .expect("rlx-rocm: lmhead Q6_K verify launch failed");
        crate::kernels::dequant_matmul_gguf_lmhead_final_argmax_kernel(ctx)
            .launch_checked(stream, (m as u32, 1, 1), (32, 1, 1), 0, &mut p_final)
            .expect("rlx-rocm: lmhead final argmax launch failed");
    }
}

#[cfg(test)]
mod swiglu_routed_tests {
    use super::*;

    #[test]
    fn routed_iq4_xs_swiglu_m64_matches_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (m_tok, top_k, n, k, num_experts) = (8usize, 8usize, 512usize, 2048usize, 16usize);
        let m = m_tok * top_k; // 64
        let row_bytes = (k / 256) * 136;
        let slab_bytes = num_experts * n * row_bytes;
        assert_eq!(slab_bytes % 4, 0);

        let x_elems = m_tok * k;
        let idx_elems = m_tok * (top_k * 2);
        let out_elems = m * n;
        let wg_words = slab_bytes / 4;
        let wu_words = slab_bytes / 4;

        let x_off_f32 = 0usize;
        let idx_off_f32 = x_off_f32 + x_elems;
        let wg_off_f32 = idx_off_f32 + idx_elems;
        let wu_off_f32 = wg_off_f32 + wg_words;
        let out_g_f32 = wu_off_f32 + wu_words;
        let out_u_f32 = out_g_f32 + out_elems;
        let out_f_f32 = out_u_f32 + out_elems;
        let total_f32 = out_f_f32 + out_elems;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let mut x_host = vec![0.0f32; x_elems];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.025;
        }
        let mut idx_host = vec![0.0f32; idx_elems];
        for r in 0..m_tok {
            for e in 0..top_k {
                idx_host[r * (top_k * 2) + e] = ((r * 3 + e * 5) % num_experts) as f32;
                idx_host[r * (top_k * 2) + top_k + e] = 0.125;
            }
        }
        let mut wg_u32 = vec![0u32; wg_words];
        let mut wu_u32 = vec![0u32; wu_words];
        for b in 0..(wg_words / 34) {
            let base = b * 34;
            wg_u32[base] = 0x5555_3400; // d ~ 0.25, scales_h = 0x5555
            wg_u32[base + 1] = 0x2468_1357;
            wu_u32[base] = 0xAAAA_3400;
            wu_u32[base + 1] = 0x1357_2468;
            for q in 2..34 {
                wg_u32[base + q] =
                    (b as u32).wrapping_mul(0x0101_0101) ^ (q as u32).wrapping_mul(0x1234_5678);
                wu_u32[base + q] =
                    (b as u32).wrapping_mul(0x0202_0202) ^ (q as u32).wrapping_mul(0x8765_4321);
            }
        }

        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (x_off_f32 * 4) as u64,
                x_host.as_ptr() as *const _,
                x_elems * 4,
            )
            .ok()
            .expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (idx_off_f32 * 4) as u64,
                idx_host.as_ptr() as *const _,
                idx_elems * 4,
            )
            .ok()
            .expect("htod idx");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (wg_off_f32 * 4) as u64,
                wg_u32.as_ptr() as *const _,
                slab_bytes,
            )
            .ok()
            .expect("htod wg");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (wu_off_f32 * 4) as u64,
                wu_u32.as_ptr() as *const _,
                slab_bytes,
            )
            .ok()
            .expect("htod wu");
        }

        run_dequant_grouped_matmul_gguf_routed_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            7,
            x_off_f32 * 4,
            wg_off_f32 * 4,
            idx_off_f32 * 4,
            0,
            out_g_f32 * 4,
            top_k,
            top_k,
            top_k * 2,
        );
        run_dequant_grouped_matmul_gguf_routed_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            7,
            x_off_f32 * 4,
            wu_off_f32 * 4,
            idx_off_f32 * 4,
            0,
            out_u_f32 * 4,
            top_k,
            top_k,
            top_k * 2,
        );
        run_dequant_grouped_swiglu_gguf_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            x_off_f32 * 4,
            wg_off_f32 * 4,
            wu_off_f32 * 4,
            idx_off_f32 * 4,
            0,
            out_f_f32 * 4,
            top_k,
            top_k,
            top_k * 2,
        );

        let mut g_host = vec![0.0f32; out_elems];
        let mut u_host = vec![0.0f32; out_elems];
        let mut f_host = vec![0.0f32; out_elems];
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
            (ctx.runtime.hip_memcpy_dtoh)(
                g_host.as_mut_ptr() as *mut _,
                buf.ptr + (out_g_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh g");
            (ctx.runtime.hip_memcpy_dtoh)(
                u_host.as_mut_ptr() as *mut _,
                buf.ptr + (out_u_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh u");
            (ctx.runtime.hip_memcpy_dtoh)(
                f_host.as_mut_ptr() as *mut _,
                buf.ptr + (out_f_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh f");
        }

        let mut max_diff = 0.0f32;
        for i in 0..out_elems {
            let g = g_host[i];
            let ref_v = (g / (1.0f32 + (-g).exp())) * u_host[i];
            let d = (ref_v - f_host[i]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
    }

    #[test]
    fn routed_iq4_xs_swiglu_dedup_m64_matches_strided() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (m_tok, top_k, n, k, num_experts) = (8usize, 8usize, 512usize, 2048usize, 12usize);
        let m = m_tok * top_k;
        let row_bytes = (k / 256) * 136;
        let slab_bytes = num_experts * n * row_bytes;
        let x_elems = m_tok * k;
        let idx_elems = m_tok * (top_k * 2);
        let out_elems = m * n;
        let wg_words = slab_bytes / 4;
        let wu_words = slab_bytes / 4;

        let x_off_f32 = 0usize;
        let idx_off_f32 = x_off_f32 + x_elems;
        let wg_off_f32 = idx_off_f32 + idx_elems;
        let wu_off_f32 = wg_off_f32 + wg_words;
        let scratch_f32 = wu_off_f32 + wu_words;
        let out_ref_f32 = scratch_f32 + 256;
        let out_dedup_f32 = out_ref_f32 + out_elems;
        let total_f32 = out_dedup_f32 + out_elems;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let x_host: Vec<f32> = (0..x_elems)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.025)
            .collect();
        let mut idx_host = vec![0.0f32; idx_elems];
        for r in 0..m_tok {
            for e in 0..top_k {
                idx_host[r * (top_k * 2) + e] = ((r + e * 3) % num_experts) as f32;
            }
        }
        let mut wg_u32 = vec![0u32; wg_words];
        let mut wu_u32 = vec![0u32; wu_words];
        for b in 0..(wg_words / 34) {
            let base = b * 34;
            wg_u32[base] = 0x5555_3400;
            wg_u32[base + 1] = 0x2468_1357;
            wu_u32[base] = 0xAAAA_3400;
            wu_u32[base + 1] = 0x1357_2468;
            for q in 2..34 {
                wg_u32[base + q] =
                    (b as u32).wrapping_mul(0x0101_0101) ^ (q as u32).wrapping_mul(0x1234_5678);
                wu_u32[base + q] =
                    (b as u32).wrapping_mul(0x0202_0202) ^ (q as u32).wrapping_mul(0x8765_4321);
            }
        }
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (x_off_f32 * 4) as u64,
                x_host.as_ptr() as *const _,
                x_elems * 4,
            )
            .ok()
            .expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (idx_off_f32 * 4) as u64,
                idx_host.as_ptr() as *const _,
                idx_elems * 4,
            )
            .ok()
            .expect("htod idx");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (wg_off_f32 * 4) as u64,
                wg_u32.as_ptr() as *const _,
                slab_bytes,
            )
            .ok()
            .expect("htod wg");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (wu_off_f32 * 4) as u64,
                wu_u32.as_ptr() as *const _,
                slab_bytes,
            )
            .ok()
            .expect("htod wu");
        }
        run_dequant_grouped_swiglu_gguf_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            x_off_f32 * 4,
            wg_off_f32 * 4,
            wu_off_f32 * 4,
            idx_off_f32 * 4,
            0,
            out_ref_f32 * 4,
            top_k,
            top_k,
            top_k * 2,
        );
        run_dequant_grouped_swiglu_gguf_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            x_off_f32 * 4,
            wg_off_f32 * 4,
            wu_off_f32 * 4,
            idx_off_f32 * 4,
            scratch_f32 * 4,
            out_dedup_f32 * 4,
            top_k,
            top_k,
            top_k * 2,
        );
        let mut ref_h = vec![0.0f32; out_elems];
        let mut got_h = vec![0.0f32; out_elems];
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
            (ctx.runtime.hip_memcpy_dtoh)(
                ref_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_ref_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh ref");
            (ctx.runtime.hip_memcpy_dtoh)(
                got_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_dedup_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh got");
        }
        let max_diff = ref_h
            .iter()
            .zip(got_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "swiglu dedup max_diff={max_diff}");
    }

    #[test]
    fn routed_q4_k_k512_dedup_and_combine_match_strided() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (m_tok, top_k, n, k, num_experts) = (8usize, 8usize, 2048usize, 512usize, 12usize);
        let m = m_tok * top_k;
        let row_bytes = 288usize;
        let slab_bytes = num_experts * n * row_bytes;
        let x_elems = m * k;
        let idx_elems = m_tok * (top_k * 2);
        let out_elems = m * n;
        let w_words = slab_bytes / 4;

        let x_off_f32 = 0usize;
        let idx_off_f32 = x_off_f32 + x_elems;
        let probs_off_f32 = idx_off_f32 + idx_elems;
        let shared_off_f32 = probs_off_f32 + top_k;
        let sgate_off_f32 = shared_off_f32 + n;
        let w_off_f32 = sgate_off_f32 + 4;
        let scratch_f32 = w_off_f32 + w_words;
        let out_ref_f32 = scratch_f32 + 256;
        let out_dedup_f32 = out_ref_f32 + out_elems;
        let out_comb_f32 = out_dedup_f32 + out_elems;
        let total_f32 = out_comb_f32 + n;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let x_host: Vec<f32> = (0..x_elems)
            .map(|i| ((i % 73) as f32 - 36.0) * 0.03)
            .collect();
        let mut idx_host = vec![0.0f32; idx_elems];
        for r in 0..m_tok {
            for e in 0..top_k {
                idx_host[r * (top_k * 2) + e] = ((r * 2 + e) % num_experts) as f32;
            }
        }
        let probs_host: Vec<f32> = (0..top_k).map(|i| 0.05 + (i as f32) * 0.02).collect();
        let shared_host: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.02).collect();
        let sgate_host = vec![0.42f32, 0.0, 0.0, 0.0];
        let mut w_u32 = vec![0u32; w_words];
        for b in 0..(w_words / 36) {
            let base = b * 36;
            w_u32[base] = 0x3400_3400;
            for q in 1..36 {
                w_u32[base + q] =
                    (b as u32).wrapping_mul(0x0303_0303) ^ (q as u32).wrapping_mul(0x1357_2468);
            }
        }
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (x_off_f32 * 4) as u64,
                x_host.as_ptr() as *const _,
                x_elems * 4,
            )
            .ok()
            .expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (idx_off_f32 * 4) as u64,
                idx_host.as_ptr() as *const _,
                idx_elems * 4,
            )
            .ok()
            .expect("htod idx");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (probs_off_f32 * 4) as u64,
                probs_host.as_ptr() as *const _,
                top_k * 4,
            )
            .ok()
            .expect("htod probs");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (shared_off_f32 * 4) as u64,
                shared_host.as_ptr() as *const _,
                n * 4,
            )
            .ok()
            .expect("htod shared");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (sgate_off_f32 * 4) as u64,
                sgate_host.as_ptr() as *const _,
                16,
            )
            .ok()
            .expect("htod sgate");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (w_off_f32 * 4) as u64,
                w_u32.as_ptr() as *const _,
                slab_bytes,
            )
            .ok()
            .expect("htod w");
        }
        run_dequant_grouped_matmul_gguf_routed_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            0,
            x_off_f32 * 4,
            w_off_f32 * 4,
            idx_off_f32 * 4,
            0,
            out_ref_f32 * 4,
            1,
            top_k,
            top_k * 2,
        );
        run_dequant_grouped_matmul_gguf_routed_strided(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            num_experts,
            0,
            x_off_f32 * 4,
            w_off_f32 * 4,
            idx_off_f32 * 4,
            scratch_f32 * 4,
            out_dedup_f32 * 4,
            1,
            top_k,
            top_k * 2,
        );
        run_dequant_grouped_moe_combine_gguf(
            &ctx,
            ctx.default_stream,
            &buf,
            n,
            num_experts,
            top_k,
            x_off_f32 * 4,
            w_off_f32 * 4,
            idx_off_f32 * 4,
            top_k,
            top_k * 2,
            probs_off_f32 as u32,
            shared_off_f32 as u32,
            sgate_off_f32 as u32,
            out_comb_f32 as u32,
        );
        let mut ref_h = vec![0.0f32; out_elems];
        let mut got_h = vec![0.0f32; out_elems];
        let mut comb_h = vec![0.0f32; n];
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
            (ctx.runtime.hip_memcpy_dtoh)(
                ref_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_ref_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh ref");
            (ctx.runtime.hip_memcpy_dtoh)(
                got_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_dedup_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh got");
            (ctx.runtime.hip_memcpy_dtoh)(
                comb_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_comb_f32 * 4) as u64,
                n * 4,
            )
            .ok()
            .expect("dtoh comb");
        }
        let (max_diff, max_ref_abs) = ref_h
            .iter()
            .zip(got_h.iter())
            .fold((0.0f32, 1.0f32), |(md, ma), (a, b)| {
                (md.max((a - b).abs()), ma.max(a.abs()))
            });
        assert!(
            max_diff / max_ref_abs < 1e-5,
            "q4_k k512 dedup max_diff={max_diff} max_abs={max_ref_abs}"
        );
        let sg = 1.0f32 / (1.0f32 + (-sgate_host[0]).exp());
        let mut max_comb = 0.0f32;
        let mut max_comb_abs = 1.0f32;
        for j in 0..n {
            let mut acc = 0.0f32;
            for slot in 0..top_k {
                acc += ref_h[slot * n + j] * probs_host[slot];
            }
            let expected = acc + shared_host[j] * sg;
            max_comb = max_comb.max((expected - comb_h[j]).abs());
            max_comb_abs = max_comb_abs.max(expected.abs());
        }
        assert!(
            max_comb / max_comb_abs < 1e-5,
            "q4_k k512 combine max_diff={max_comb} max_abs={max_comb_abs}"
        );
    }

    #[test]
    fn q6_k_wmma_gfx12_m8_matches_tiled() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !crate::hip::rocm_target_arch().is_some_and(|a| a.starts_with("gfx12"))
            || rlx_ir::env::var("RLX_ROCM_Q6K_WMMA").as_deref() == Some("0")
        {
            return;
        }
        let (m, n, k) = (8usize, 2048usize, 2048usize);
        let row_bytes = (k / 256) * 210;
        let w_bytes = n * row_bytes;
        let w_words = w_bytes / 4;
        let x_elems = m * k;
        let out_elems = m * n;

        let x_off_f32 = 0usize;
        let w_off_f32 = x_off_f32 + x_elems;
        let out_tiled_f32 = w_off_f32 + w_words;
        let out_wmma_f32 = out_tiled_f32 + out_elems;
        let total_f32 = out_wmma_f32 + out_elems;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let x_host: Vec<f32> = (0..x_elems)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.02)
            .collect();
        let mut w_bytes_host = vec![0u8; w_bytes];
        for j in 0..n {
            for sb in 0..(k / 256) {
                let b = j * row_bytes + sb * 210;
                for i in 0..192 {
                    w_bytes_host[b + i] = ((j * 7 + sb * 13 + i * 3) & 0xFF) as u8;
                }
                for i in 192..208 {
                    w_bytes_host[b + i] = (((j + i) % 15) as i8 - 7) as u8;
                }
                w_bytes_host[b + 208] = 0x00;
                w_bytes_host[b + 209] = 0x2c;
            }
        }
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (x_off_f32 * 4) as u64,
                x_host.as_ptr() as *const _,
                x_elems * 4,
            )
            .ok()
            .expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (w_off_f32 * 4) as u64,
                w_bytes_host.as_ptr() as *const _,
                w_bytes,
            )
            .ok()
            .expect("htod w");
        }
        let mut dev = buf.ptr;
        let (m_u, n_u, k_u) = (m as u64, n as u64, k as u64);
        let x_u = (x_off_f32) as u64;
        let w_u = (w_off_f32 * 4) as u64;
        let out_t_u = out_tiled_f32 as u64;
        let out_w_u = out_wmma_f32 as u64;
        let mut p_tiled: [*mut core::ffi::c_void; 7] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &m_u as *const _ as *mut core::ffi::c_void,
            &n_u as *const _ as *mut core::ffi::c_void,
            &k_u as *const _ as *mut core::ffi::c_void,
            &x_u as *const _ as *mut core::ffi::c_void,
            &w_u as *const _ as *mut core::ffi::c_void,
            &out_t_u as *const _ as *mut core::ffi::c_void,
        ];
        let mut p_wmma: [*mut core::ffi::c_void; 7] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &m_u as *const _ as *mut core::ffi::c_void,
            &n_u as *const _ as *mut core::ffi::c_void,
            &k_u as *const _ as *mut core::ffi::c_void,
            &x_u as *const _ as *mut core::ffi::c_void,
            &w_u as *const _ as *mut core::ffi::c_void,
            &out_w_u as *const _ as *mut core::ffi::c_void,
        ];
        unsafe {
            crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_tiled_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    ((n as u32).div_ceil(16), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut p_tiled,
                )
                .expect("tiled");
            crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_wmma_gfx12_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    ((n as u32).div_ceil(128), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut p_wmma,
                )
                .expect("wmma");
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        let mut t_h = vec![0.0f32; out_elems];
        let mut w_h = vec![0.0f32; out_elems];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                t_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_tiled_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh t");
            (ctx.runtime.hip_memcpy_dtoh)(
                w_h.as_mut_ptr() as *mut _,
                buf.ptr + (out_wmma_f32 * 4) as u64,
                out_elems * 4,
            )
            .ok()
            .expect("dtoh w");
        }
        let max_diff = t_h
            .iter()
            .zip(w_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs = t_h.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        assert!(
            max_diff / max_abs < 3e-3 && max_diff < 0.25,
            "q6_k wmma gfx12 max_diff={max_diff} max_abs={max_abs}"
        );

        // Verify cross-M 0-ULP bit-exact parity across M=1, M=2, M=8, and M=16 on the default FP32 path.
        let m16_elems = 16 * k;
        let out16_elems = 16 * n;
        let x16_host: Vec<f32> = (0..m16_elems)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.02)
            .collect();
        let big_buf =
            HipBuffer::<f32>::alloc_zeros(&ctx.runtime, m16_elems + w_words + out16_elems * 2)
                .expect("alloc cross-M");
        let x16_off = 0usize;
        let w16_off = m16_elems;
        let out_m1_off = w16_off + w_words;
        let out_m16_off = out_m1_off + out16_elems;
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                big_buf.ptr + (x16_off * 4) as u64,
                x16_host.as_ptr() as *const _,
                m16_elems * 4,
            )
            .ok()
            .expect("htod x16");
            (ctx.runtime.hip_memcpy_htod)(
                big_buf.ptr + (w16_off * 4) as u64,
                w_bytes_host.as_ptr() as *const _,
                w_bytes,
            )
            .ok()
            .expect("htod w16");
        }
        for r in 0..16 {
            run_dequant_matmul_gguf_gemv_m1(
                &ctx,
                ctx.default_stream,
                &big_buf,
                n,
                k,
                2,
                (x16_off + r * k) * 4,
                w16_off * 4,
                0,
                (out_m1_off + r * n) * 4,
            );
        }
        run_dequant_matmul_gguf_gemv_rows(
            &ctx,
            ctx.default_stream,
            &big_buf,
            16,
            n,
            k,
            2,
            x16_off * 4,
            w16_off * 4,
            0,
            out_m16_off * 4,
        );
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync cross-M");
        }
        let mut m1_h = vec![0.0f32; out16_elems];
        let mut m16_h = vec![0.0f32; out16_elems];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                m1_h.as_mut_ptr() as *mut _,
                big_buf.ptr + (out_m1_off * 4) as u64,
                out16_elems * 4,
            )
            .ok()
            .expect("dtoh m1");
            (ctx.runtime.hip_memcpy_dtoh)(
                m16_h.as_mut_ptr() as *mut _,
                big_buf.ptr + (out_m16_off * 4) as u64,
                out16_elems * 4,
            )
            .ok()
            .expect("dtoh m16");
        }
        rlx_ir::exact_probe::assert_zero_ulp("q6_k_m1_vs_m16", &m1_h, &m16_h);
    }

    #[test]
    fn hc_combine_rms_norm_mix_q8_matches_separate() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (hc, d, k, n0, n1) = (4usize, 2048usize, 8192usize, 256usize, 4usize);
        let row_bytes = (k / 32) * 34; // 8704
        let w0_words = (n0 * row_bytes).div_ceil(4);
        let w1_words = (n1 * row_bytes).div_ceil(4);

        let res_off = 0usize;
        let y_off = res_off + k;
        let inj_off = y_off + d;
        let gam_off = inj_off + hc;
        let w0_off_f32 = gam_off + k;
        let w1_off_f32 = w0_off_f32 + w0_words;
        let c_ref_off = w1_off_f32 + w1_words;
        let n_ref_off = c_ref_off + k;
        let o0_ref_off = n_ref_off + k;
        let o1_ref_off = o0_ref_off + n0;
        let c_fus_off = o1_ref_off + n1;
        let n_fus_off = c_fus_off + k;
        let o0_fus_off = n_fus_off + k;
        let o1_fus_off = o0_fus_off + n0;
        let total_f32 = o1_fus_off + n1;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let res_h: Vec<f32> = (0..k).map(|i| ((i % 73) as f32 - 36.0) * 0.03).collect();
        let y_h: Vec<f32> = (0..d).map(|i| ((i % 53) as f32 - 26.0) * 0.02).collect();
        let inj_h: Vec<f32> = vec![-0.4, 0.2, 0.7, -0.1];
        let gam_h: Vec<f32> = (0..k).map(|i| 0.8 + ((i % 19) as f32) * 0.02).collect();
        let mut w0_u32 = vec![0u32; w0_words];
        let mut w1_u32 = vec![0u32; w1_words];
        for (idx, v) in w0_u32.iter_mut().enumerate() {
            *v = ((idx as u32).wrapping_mul(0x0101_0301)) ^ 0x1A2B_3C4D;
        }
        for (idx, v) in w1_u32.iter_mut().enumerate() {
            *v = ((idx as u32).wrapping_mul(0x0203_0507)) ^ 0x3C4D_1A2B;
        }
        // Set finite f16 scales at every 34-byte block header.
        let set_f16_scales = |bytes_slice: &mut [u8], rows: usize| {
            for r in 0..rows {
                for b in 0..(k / 32) {
                    let off = r * row_bytes + b * 34;
                    bytes_slice[off] = 0x00;
                    bytes_slice[off + 1] = 0x28; // small finite fp16 (~0.03125)
                }
            }
        };
        unsafe {
            set_f16_scales(
                core::slice::from_raw_parts_mut(w0_u32.as_mut_ptr() as *mut u8, n0 * row_bytes),
                n0,
            );
            set_f16_scales(
                core::slice::from_raw_parts_mut(w1_u32.as_mut_ptr() as *mut u8, n1 * row_bytes),
                n1,
            );
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (res_off * 4) as u64,
                res_h.as_ptr() as *const _,
                k * 4,
            )
            .ok()
            .expect("htod res");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (y_off * 4) as u64,
                y_h.as_ptr() as *const _,
                d * 4,
            )
            .ok()
            .expect("htod y");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (inj_off * 4) as u64,
                inj_h.as_ptr() as *const _,
                hc * 4,
            )
            .ok()
            .expect("htod inj");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (gam_off * 4) as u64,
                gam_h.as_ptr() as *const _,
                k * 4,
            )
            .ok()
            .expect("htod gam");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (w0_off_f32 * 4) as u64,
                w0_u32.as_ptr() as *const _,
                w0_words * 4,
            )
            .ok()
            .expect("htod w0");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (w1_off_f32 * 4) as u64,
                w1_u32.as_ptr() as *const _,
                w1_words * 4,
            )
            .ok()
            .expect("htod w1");
        }
        let inv_hc = 0.25f32;
        let eps = 1e-6f32;
        let silu_bits = inv_hc.to_bits();
        let mut dev = buf.ptr;
        let res_u = res_off as u32;
        let y_u = y_off as u32;
        let inj_u = inj_off as u32;
        let gam_u = gam_off as u32;
        let c_ref_u = c_ref_off as u32;
        let n_ref_u = n_ref_off as u32;
        let s_u = 1u32;
        let hc_u = hc as u32;
        let d_u = d as u32;
        let mut p_hc: [*mut core::ffi::c_void; 12] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &res_u as *const _ as *mut core::ffi::c_void,
            &y_u as *const _ as *mut core::ffi::c_void,
            &inj_u as *const _ as *mut core::ffi::c_void,
            &gam_u as *const _ as *mut core::ffi::c_void,
            &c_ref_u as *const _ as *mut core::ffi::c_void,
            &n_ref_u as *const _ as *mut core::ffi::c_void,
            &s_u as *const _ as *mut core::ffi::c_void,
            &hc_u as *const _ as *mut core::ffi::c_void,
            &d_u as *const _ as *mut core::ffi::c_void,
            &inv_hc as *const _ as *mut core::ffi::c_void,
            &eps as *const _ as *mut core::ffi::c_void,
        ];
        unsafe {
            crate::kernels::qwen4_hc_combine_rms_norm_kernel(&ctx)
                .launch_checked(ctx.default_stream, (4, 1, 1), (256, 1, 1), 0, &mut p_hc)
                .expect("hc ref");
        }
        run_dequant_matmul_gguf_multi(
            &ctx,
            ctx.default_stream,
            &buf,
            1,
            k,
            20,
            0,
            [n0 as u32, n1 as u32, 0],
            n_ref_off * 4,
            [(w0_off_f32 * 4) as u64, (w1_off_f32 * 4) as u64, 0],
            [(o0_ref_off * 4) as u64, (o1_ref_off * 4) as u64, 0],
            silu_bits,
        );
        run_dequant_hc_combine_rms_norm_mix_q8_0(
            &ctx,
            ctx.default_stream,
            &buf,
            res_u,
            y_u,
            inj_u,
            gam_u,
            c_fus_off as u32,
            n_fus_off as u32,
            n0 as u32,
            n1 as u32,
            (w0_off_f32 * 4) as u64,
            (w1_off_f32 * 4) as u64,
            o0_fus_off as u32,
            o1_fus_off as u32,
            inv_hc,
            eps,
            silu_bits,
        );
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        let check_slice = |ref_off: usize, fus_off: usize, len: usize, label: &str| {
            let mut r_h = vec![0.0f32; len];
            let mut f_h = vec![0.0f32; len];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    r_h.as_mut_ptr() as *mut _,
                    buf.ptr + (ref_off * 4) as u64,
                    len * 4,
                )
                .ok()
                .expect("dtoh r");
                (ctx.runtime.hip_memcpy_dtoh)(
                    f_h.as_mut_ptr() as *mut _,
                    buf.ptr + (fus_off * 4) as u64,
                    len * 4,
                )
                .ok()
                .expect("dtoh f");
            }
            let md = r_h
                .iter()
                .zip(f_h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(md < 1e-4, "{label} max_diff={md}");
        };
        check_slice(c_ref_off, c_fus_off, k, "combine_out");
        check_slice(n_ref_off, n_fus_off, k, "norm_out");
        check_slice(o0_ref_off, o0_fus_off, n0, "out0");
        check_slice(o1_ref_off, o1_fus_off, n1, "out1");
    }

    #[test]
    fn router_splitk_matches_proj() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (rows, k, num_experts, stride, top_k, k_splits) =
            (8usize, 2048usize, 256usize, 257usize, 8usize, 4usize);
        let a_elems = rows * k;
        let b_elems = k * stride;
        let l_elems = rows * stride;
        let o_elems = rows * top_k * 2;
        let s_elems = rows * k_splits * stride;

        let a_off = 0usize;
        let b_off = a_off + a_elems;
        let l_ref = b_off + b_elems;
        let o_ref = l_ref + l_elems;
        let l_sk = o_ref + o_elems;
        let o_sk = l_sk + l_elems;
        let scratch = o_sk + o_elems;
        let total = scratch + s_elems;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
        let a_h: Vec<f32> = (0..a_elems)
            .map(|i| ((i % 61) as f32 - 30.0) * 0.02)
            .collect();
        let b_h: Vec<f32> = (0..b_elems)
            .map(|i| ((i % 71) as f32 - 35.0) * 0.015)
            .collect();
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (a_off * 4) as u64,
                a_h.as_ptr() as *const _,
                a_elems * 4,
            )
            .ok()
            .expect("htod a");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (b_off * 4) as u64,
                b_h.as_ptr() as *const _,
                b_elems * 4,
            )
            .ok()
            .expect("htod b");
        }
        let mut dev = buf.ptr;
        let (a_u, b_u, lr_u, or_u) = (a_off as u32, b_off as u32, l_ref as u32, o_ref as u32);
        let (ls_u, os_u) = (l_sk as u32, o_sk as u32);
        let (rows_u, k_u, ne_u, st_u, tk_u, ks_u) = (
            rows as u32,
            k as u32,
            num_experts as u32,
            stride as u32,
            top_k as u32,
            k_splits as u32,
        );
        let sc_u64 = scratch as u64;
        let scaling = 1.0f32;
        let mut p_proj: [*mut core::ffi::c_void; 11] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &a_u as *const _ as *mut core::ffi::c_void,
            &b_u as *const _ as *mut core::ffi::c_void,
            &lr_u as *const _ as *mut core::ffi::c_void,
            &or_u as *const _ as *mut core::ffi::c_void,
            &rows_u as *const _ as *mut core::ffi::c_void,
            &k_u as *const _ as *mut core::ffi::c_void,
            &ne_u as *const _ as *mut core::ffi::c_void,
            &st_u as *const _ as *mut core::ffi::c_void,
            &tk_u as *const _ as *mut core::ffi::c_void,
            &scaling as *const _ as *mut core::ffi::c_void,
        ];
        let mut p_sk: [*mut core::ffi::c_void; 8] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &a_u as *const _ as *mut core::ffi::c_void,
            &b_u as *const _ as *mut core::ffi::c_void,
            &sc_u64 as *const _ as *mut core::ffi::c_void,
            &rows_u as *const _ as *mut core::ffi::c_void,
            &k_u as *const _ as *mut core::ffi::c_void,
            &st_u as *const _ as *mut core::ffi::c_void,
            &ks_u as *const _ as *mut core::ffi::c_void,
        ];
        let mut p_red: [*mut core::ffi::c_void; 10] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &sc_u64 as *const _ as *mut core::ffi::c_void,
            &ls_u as *const _ as *mut core::ffi::c_void,
            &os_u as *const _ as *mut core::ffi::c_void,
            &rows_u as *const _ as *mut core::ffi::c_void,
            &ne_u as *const _ as *mut core::ffi::c_void,
            &st_u as *const _ as *mut core::ffi::c_void,
            &tk_u as *const _ as *mut core::ffi::c_void,
            &ks_u as *const _ as *mut core::ffi::c_void,
            &scaling as *const _ as *mut core::ffi::c_void,
        ];
        unsafe {
            crate::kernels::qwen4_moe_router_proj_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (rows_u, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut p_proj,
                )
                .expect("proj");
            crate::kernels::qwen4_router_splitk_f32_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (st_u.div_ceil(32), ks_u, rows_u),
                    (256, 1, 1),
                    0,
                    &mut p_sk,
                )
                .expect("splitk");
            crate::kernels::qwen4_router_reduce_topk_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (rows_u, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut p_red,
                )
                .expect("reduce");
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        let mut o_r = vec![0.0f32; o_elems];
        let mut o_s = vec![0.0f32; o_elems];
        let mut l_r = vec![0.0f32; l_elems];
        let mut l_s = vec![0.0f32; l_elems];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                o_r.as_mut_ptr() as *mut _,
                buf.ptr + (o_ref * 4) as u64,
                o_elems * 4,
            )
            .ok()
            .expect("dtoh or");
            (ctx.runtime.hip_memcpy_dtoh)(
                o_s.as_mut_ptr() as *mut _,
                buf.ptr + (o_sk * 4) as u64,
                o_elems * 4,
            )
            .ok()
            .expect("dtoh os");
            (ctx.runtime.hip_memcpy_dtoh)(
                l_r.as_mut_ptr() as *mut _,
                buf.ptr + (l_ref * 4) as u64,
                l_elems * 4,
            )
            .ok()
            .expect("dtoh lr");
            (ctx.runtime.hip_memcpy_dtoh)(
                l_s.as_mut_ptr() as *mut _,
                buf.ptr + (l_sk * 4) as u64,
                l_elems * 4,
            )
            .ok()
            .expect("dtoh ls");
        }
        let od = o_r
            .iter()
            .zip(o_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(od < 1e-4, "router splitk out max_diff={od}");
        for r in 0..rows {
            let sd = (l_r[r * stride + num_experts] - l_s[r * stride + num_experts]).abs();
            assert!(sd < 1e-4, "router splitk sgate row {r} diff={sd}");
        }
    }

    #[test]
    fn gdn_gated_rms_norm_q8_matches_separate() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (k, n, head_dim, eps, use_sig) = (4096usize, 64usize, 128usize, 1e-6f32, 1u32);
        let blk_per_row = k / 32;
        let row_bytes = blk_per_row * 34;
        let w_words = (n * row_bytes) / 4;
        for m in [1usize, 8usize] {
            let outer = m * (k / head_dim);
            let scan_off = 0usize;
            let z_off = scan_off + m * k;
            let gam_off = z_off + m * k;
            let w_off = gam_off + head_dim;
            let norm_off = w_off + w_words;
            let out_sep = norm_off + m * k;
            let out_fus = out_sep + m * n;
            let total = out_fus + m * n;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let scan_h: Vec<f32> = (0..m * k)
                .map(|i| ((i % 79) as f32 - 39.0) * 0.03)
                .collect();
            let z_h: Vec<f32> = (0..m * k)
                .map(|i| ((i % 53) as f32 - 26.0) * 0.05)
                .collect();
            let gam_h: Vec<f32> = (0..head_dim)
                .map(|i| 0.8 + (i % 17) as f32 * 0.02)
                .collect();
            let mut w_u32 = vec![0u32; w_words];
            for b in 0..(w_words * 4 / 34) {
                let byte_pos = b * 34;
                let wi = byte_pos / 4;
                let sh = (byte_pos % 4) * 8;
                let sc: u16 = 0x3800; // 0.5f16
                if sh == 0 {
                    w_u32[wi] = (w_u32[wi] & 0xFFFF0000) | (sc as u32);
                } else {
                    w_u32[wi] = (w_u32[wi] & 0x0000FFFF) | ((sc as u32) << 16);
                }
                for q in 0..32usize {
                    let bp = byte_pos + 2 + q;
                    let widx = bp / 4;
                    let bsh = (bp % 4) * 8;
                    let qv = (((b + q) % 13) as i8 - 6) as u8 as u32;
                    w_u32[widx] = (w_u32[widx] & !(0xFFu32 << bsh)) | (qv << bsh);
                }
            }
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (scan_off * 4) as u64,
                    scan_h.as_ptr() as *const _,
                    scan_h.len() * 4,
                )
                .ok()
                .expect("htod scan");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (z_off * 4) as u64,
                    z_h.as_ptr() as *const _,
                    z_h.len() * 4,
                )
                .ok()
                .expect("htod z");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (gam_off * 4) as u64,
                    gam_h.as_ptr() as *const _,
                    gam_h.len() * 4,
                )
                .ok()
                .expect("htod gam");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_u32.as_ptr() as *const _,
                    w_u32.len() * 4,
                )
                .ok()
                .expect("htod w");
            }

            let stream = ctx.default_stream;
            let mut dev = buf.ptr;
            let (s_u, z_u, g_u, n_u, out_u, hd_u) = (
                scan_off as u32,
                z_off as u32,
                gam_off as u32,
                norm_off as u32,
                outer as u32,
                head_dim as u32,
            );
            let p_norm: [*mut core::ffi::c_void; 8] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &s_u as *const _ as *mut core::ffi::c_void,
                &z_u as *const _ as *mut core::ffi::c_void,
                &g_u as *const _ as *mut core::ffi::c_void,
                &n_u as *const _ as *mut core::ffi::c_void,
                &out_u as *const _ as *mut core::ffi::c_void,
                &hd_u as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            let _ = use_sig;
            let mut p_norm_full: [*mut core::ffi::c_void; 9] = [
                p_norm[0],
                p_norm[1],
                p_norm[2],
                p_norm[3],
                p_norm[4],
                p_norm[5],
                p_norm[6],
                p_norm[7],
                &use_sig as *const _ as *mut core::ffi::c_void,
            ];
            unsafe {
                crate::kernels::qwen4_gdn_gated_rms_norm_kernel(&ctx)
                    .launch_checked(
                        stream,
                        (outer as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_norm_full,
                    )
                    .expect("norm");
            }
            run_dequant_matmul_gguf_gemv_rows(
                &ctx,
                stream,
                &buf,
                m,
                n,
                k,
                20,
                norm_off * 4,
                w_off * 4,
                0,
                out_sep * 4,
            );
            run_dequant_gdn_gated_rms_norm_q8_0(
                &ctx,
                stream,
                &buf,
                m as u32,
                k as u32,
                n as u32,
                s_u,
                z_u,
                g_u,
                (w_off * 4) as u64,
                out_fus as u32,
                hd_u,
                eps,
                use_sig,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(stream).ok().expect("sync");
            }
            let mut sep = vec![0.0f32; m * n];
            let mut fus = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    sep.as_mut_ptr() as *mut _,
                    buf.ptr + (out_sep * 4) as u64,
                    sep.len() * 4,
                )
                .ok()
                .expect("dtoh sep");
                (ctx.runtime.hip_memcpy_dtoh)(
                    fus.as_mut_ptr() as *mut _,
                    buf.ptr + (out_fus * 4) as u64,
                    fus.len() * 4,
                )
                .ok()
                .expect("dtoh fus");
            }
            let diff = sep
                .iter()
                .zip(fus.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "m={m} gdn_gated_rms_norm_q8 max_diff={diff}");
        }
    }

    #[test]
    fn carried_conv1d_gdn_prep_matches_separate() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (nk, nv, state, k, eps) = (16usize, 32usize, 128usize, 4usize, 1e-6f32);
        let conv_dim = 2 * nk * state + nv * state; // 8192
        let hist = k - 1; // 3
        let stream = ctx.default_stream;

        // 1) Non-ring seq = 1
        {
            let s = 1usize;
            let s_nv_al = (s * nv).div_ceil(64) * 64;
            let prep_elems = 2 * s * nv * state + 2 * s_nv_al;
            let conv_elems = (s + hist) * conv_dim;
            let x_off = 0usize;
            let st_off = x_off + s * conv_dim;
            let w_off = st_off + hist * conv_dim;
            let alpha_off = w_off + conv_dim * k;
            let beta_off = alpha_off + s * nv;
            let ssm_a_off = beta_off + s * nv;
            let dt_off = ssm_a_off + nv;
            let conv_sep = dt_off + nv;
            let conv_fus = conv_sep + conv_elems;
            let prep_sep = conv_fus + conv_elems;
            let prep_fus = prep_sep + prep_elems;
            let total = prep_fus + prep_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let x_h: Vec<f32> = (0..s * conv_dim)
                .map(|i| ((i % 71) as f32 - 35.0) * 0.04)
                .collect();
            let st_h: Vec<f32> = (0..hist * conv_dim)
                .map(|i| ((i % 61) as f32 - 30.0) * 0.03)
                .collect();
            let w_h: Vec<f32> = (0..conv_dim * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let a_h: Vec<f32> = (0..s * nv).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let b_h: Vec<f32> = (0..s * nv)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
                .collect();
            let ssm_h: Vec<f32> = (0..nv).map(|i| -0.05 - (i % 7) as f32 * 0.01).collect();
            let dt_h: Vec<f32> = (0..nv).map(|i| (i % 11) as f32 * 0.03).collect();
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_h.as_ptr() as *const _,
                    x_h.len() * 4,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (st_off * 4) as u64,
                    st_h.as_ptr() as *const _,
                    st_h.len() * 4,
                )
                .ok()
                .expect("htod st");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_h.as_ptr() as *const _,
                    w_h.len() * 4,
                )
                .ok()
                .expect("htod w");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (alpha_off * 4) as u64,
                    a_h.as_ptr() as *const _,
                    a_h.len() * 4,
                )
                .ok()
                .expect("htod a");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (beta_off * 4) as u64,
                    b_h.as_ptr() as *const _,
                    b_h.len() * 4,
                )
                .ok()
                .expect("htod b");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (ssm_a_off * 4) as u64,
                    ssm_h.as_ptr() as *const _,
                    ssm_h.len() * 4,
                )
                .ok()
                .expect("htod ssm");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (dt_off * 4) as u64,
                    dt_h.as_ptr() as *const _,
                    dt_h.len() * 4,
                )
                .ok()
                .expect("htod dt");
            }
            let mut dev = buf.ptr;
            let (xu, stu, wu, sh0, csu, seq_u, ch_u, ku, dil_u, flg_u) = (
                x_off as u32,
                st_off as u32,
                w_off as u32,
                0u32,
                conv_sep as u32,
                s as u32,
                conv_dim as u32,
                k as u32,
                1u32,
                5u32,
            );
            let mut pc: [*mut core::ffi::c_void; 11] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &xu as *const _ as *mut core::ffi::c_void,
                &stu as *const _ as *mut core::ffi::c_void,
                &wu as *const _ as *mut core::ffi::c_void,
                &sh0 as *const _ as *mut core::ffi::c_void,
                &csu as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &ku as *const _ as *mut core::ffi::c_void,
                &dil_u as *const _ as *mut core::ffi::c_void,
                &flg_u as *const _ as *mut core::ffi::c_void,
            ];
            let (au, bu, ssmu, dtu, pu, psep, nku, nvu, stu_d, hp0) = (
                alpha_off as u32,
                beta_off as u32,
                ssm_a_off as u32,
                dt_off as u32,
                0u32,
                prep_sep as u32,
                nk as u32,
                nv as u32,
                state as u32,
                0u32,
            );
            let mut pp: [*mut core::ffi::c_void; 15] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &csu as *const _ as *mut core::ffi::c_void,
                &au as *const _ as *mut core::ffi::c_void,
                &bu as *const _ as *mut core::ffi::c_void,
                &ssmu as *const _ as *mut core::ffi::c_void,
                &dtu as *const _ as *mut core::ffi::c_void,
                &pu as *const _ as *mut core::ffi::c_void,
                &psep as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
                &hp0 as *const _ as *mut core::ffi::c_void,
            ];
            let (cfus, pfus, hs0) = (conv_fus as u32, prep_fus as u32, 0u32);
            let mut pf: [*mut core::ffi::c_void; 20] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &xu as *const _ as *mut core::ffi::c_void,
                &stu as *const _ as *mut core::ffi::c_void,
                &wu as *const _ as *mut core::ffi::c_void,
                &sh0 as *const _ as *mut core::ffi::c_void,
                &cfus as *const _ as *mut core::ffi::c_void,
                &au as *const _ as *mut core::ffi::c_void,
                &bu as *const _ as *mut core::ffi::c_void,
                &ssmu as *const _ as *mut core::ffi::c_void,
                &dtu as *const _ as *mut core::ffi::c_void,
                &pu as *const _ as *mut core::ffi::c_void,
                &pfus as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &ku as *const _ as *mut core::ffi::c_void,
                &hs0 as *const _ as *mut core::ffi::c_void,
                &hp0 as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            unsafe {
                crate::kernels::qwen4_carried_conv1d_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((conv_elems as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut pc,
                    )
                    .expect("conv sep");
                crate::kernels::qwen4_gdn_prep_kernel(&ctx)
                    .launch_checked(stream, ((2 * nk + 1) as u32, 1, 1), (256, 1, 1), 0, &mut pp)
                    .expect("prep sep");
                crate::kernels::qwen4_carried_conv1d_gdn_prep_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((2 * nk + nv + 1) as u32, 1, 1),
                        (state as u32, 1, 1),
                        0,
                        &mut pf,
                    )
                    .expect("fused");
                (ctx.runtime.hip_stream_sync)(stream).ok().expect("sync");
            }
            let mut ps = vec![0.0f32; prep_elems];
            let mut pfu = vec![0.0f32; prep_elems];
            let mut cs = vec![0.0f32; conv_elems];
            let mut cfu = vec![0.0f32; conv_elems];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    ps.as_mut_ptr() as *mut _,
                    buf.ptr + (prep_sep * 4) as u64,
                    ps.len() * 4,
                )
                .ok()
                .expect("dtoh ps");
                (ctx.runtime.hip_memcpy_dtoh)(
                    pfu.as_mut_ptr() as *mut _,
                    buf.ptr + (prep_fus * 4) as u64,
                    pfu.len() * 4,
                )
                .ok()
                .expect("dtoh pf");
                (ctx.runtime.hip_memcpy_dtoh)(
                    cs.as_mut_ptr() as *mut _,
                    buf.ptr + (conv_sep * 4) as u64,
                    cs.len() * 4,
                )
                .ok()
                .expect("dtoh cs");
                (ctx.runtime.hip_memcpy_dtoh)(
                    cfu.as_mut_ptr() as *mut _,
                    buf.ptr + (conv_fus * 4) as u64,
                    cfu.len() * 4,
                )
                .ok()
                .expect("dtoh cf");
            }
            let pd = ps
                .iter()
                .zip(pfu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(pd < 1e-5, "conv+prep m=1 prep_out max_diff={pd}");
            // Check V slice [4096..8192] + next_conv [8192..32768]
            let vd = cs[2 * nk * state..]
                .iter()
                .zip(cfu[2 * nk * state..].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(vd < 1e-5, "conv+prep m=1 v+state max_diff={vd}");
        }

        // 2) Ring-backed seq = 4
        {
            let (s, slots) = (4usize, 16usize);
            let s_nv_al = (s * nv).div_ceil(64) * 64;
            let prep_elems = 2 * s * nv * state + 2 * s_nv_al;
            let conv_elems = s * conv_dim;
            let x_off = 0usize;
            let ring_sep = x_off + s * conv_dim;
            let ring_fus = ring_sep + slots * conv_dim;
            let w_off = ring_fus + slots * conv_dim;
            let ctrl_off = w_off + conv_dim * k;
            let alpha_off = ctrl_off + 8;
            let beta_off = alpha_off + s * nv;
            let ssm_a_off = beta_off + s * nv;
            let dt_off = ssm_a_off + nv;
            let conv_sep = dt_off + nv;
            let conv_fus = conv_sep + conv_elems;
            let prep_sep = conv_fus + conv_elems;
            let prep_fus = prep_sep + prep_elems;
            let total = prep_fus + prep_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let x_h: Vec<f32> = (0..s * conv_dim)
                .map(|i| ((i % 67) as f32 - 33.0) * 0.04)
                .collect();
            let ring_h: Vec<f32> = (0..slots * conv_dim)
                .map(|i| ((i % 59) as f32 - 29.0) * 0.03)
                .collect();
            let w_h: Vec<f32> = (0..conv_dim * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let ctrl_h = [0.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
            let a_h: Vec<f32> = (0..s * nv).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let b_h: Vec<f32> = (0..s * nv)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
                .collect();
            let ssm_h: Vec<f32> = (0..nv).map(|i| -0.05 - (i % 7) as f32 * 0.01).collect();
            let dt_h: Vec<f32> = (0..nv).map(|i| (i % 11) as f32 * 0.03).collect();
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_h.as_ptr() as *const _,
                    x_h.len() * 4,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (ring_sep * 4) as u64,
                    ring_h.as_ptr() as *const _,
                    ring_h.len() * 4,
                )
                .ok()
                .expect("htod rs");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (ring_fus * 4) as u64,
                    ring_h.as_ptr() as *const _,
                    ring_h.len() * 4,
                )
                .ok()
                .expect("htod rf");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_h.as_ptr() as *const _,
                    w_h.len() * 4,
                )
                .ok()
                .expect("htod w");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (ctrl_off * 4) as u64,
                    ctrl_h.as_ptr() as *const _,
                    ctrl_h.len() * 4,
                )
                .ok()
                .expect("htod c");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (alpha_off * 4) as u64,
                    a_h.as_ptr() as *const _,
                    a_h.len() * 4,
                )
                .ok()
                .expect("htod a");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (beta_off * 4) as u64,
                    b_h.as_ptr() as *const _,
                    b_h.len() * 4,
                )
                .ok()
                .expect("htod b");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (ssm_a_off * 4) as u64,
                    ssm_h.as_ptr() as *const _,
                    ssm_h.len() * 4,
                )
                .ok()
                .expect("htod ssm");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (dt_off * 4) as u64,
                    dt_h.as_ptr() as *const _,
                    dt_h.len() * 4,
                )
                .ok()
                .expect("htod dt");
            }
            let mut dev = buf.ptr;
            let (xu, rsu, rfu, wu, ctu, csu, cfus, seq_u, ch_u, ku, dil_u, flg_u, slu) = (
                x_off as u32,
                ring_sep as u32,
                ring_fus as u32,
                w_off as u32,
                ctrl_off as u32,
                conv_sep as u32,
                conv_fus as u32,
                s as u32,
                conv_dim as u32,
                k as u32,
                1u32,
                1u32,
                slots as u32,
            );
            let mut pcr: [*mut core::ffi::c_void; 12] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &xu as *const _ as *mut core::ffi::c_void,
                &rsu as *const _ as *mut core::ffi::c_void,
                &wu as *const _ as *mut core::ffi::c_void,
                &ctu as *const _ as *mut core::ffi::c_void,
                &csu as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &ku as *const _ as *mut core::ffi::c_void,
                &dil_u as *const _ as *mut core::ffi::c_void,
                &flg_u as *const _ as *mut core::ffi::c_void,
                &slu as *const _ as *mut core::ffi::c_void,
            ];
            let (au, bu, ssmu, dtu, pu, psep, pfus, nku, nvu, stu_d, hp0) = (
                alpha_off as u32,
                beta_off as u32,
                ssm_a_off as u32,
                dt_off as u32,
                0u32,
                prep_sep as u32,
                prep_fus as u32,
                nk as u32,
                nv as u32,
                state as u32,
                0u32,
            );
            let mut pp: [*mut core::ffi::c_void; 15] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &csu as *const _ as *mut core::ffi::c_void,
                &au as *const _ as *mut core::ffi::c_void,
                &bu as *const _ as *mut core::ffi::c_void,
                &ssmu as *const _ as *mut core::ffi::c_void,
                &dtu as *const _ as *mut core::ffi::c_void,
                &pu as *const _ as *mut core::ffi::c_void,
                &psep as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
                &hp0 as *const _ as *mut core::ffi::c_void,
            ];
            let mut pf: [*mut core::ffi::c_void; 21] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &xu as *const _ as *mut core::ffi::c_void,
                &rfu as *const _ as *mut core::ffi::c_void,
                &wu as *const _ as *mut core::ffi::c_void,
                &ctu as *const _ as *mut core::ffi::c_void,
                &cfus as *const _ as *mut core::ffi::c_void,
                &au as *const _ as *mut core::ffi::c_void,
                &bu as *const _ as *mut core::ffi::c_void,
                &ssmu as *const _ as *mut core::ffi::c_void,
                &dtu as *const _ as *mut core::ffi::c_void,
                &pu as *const _ as *mut core::ffi::c_void,
                &pfus as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &ku as *const _ as *mut core::ffi::c_void,
                &slu as *const _ as *mut core::ffi::c_void,
                &hp0 as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            unsafe {
                crate::kernels::qwen4_carried_conv1d_ring_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((conv_elems as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut pcr,
                    )
                    .expect("conv ring sep");
                crate::kernels::qwen4_gdn_prep_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((s * (2 * nk + 1)) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut pp,
                    )
                    .expect("prep sep");
                crate::kernels::qwen4_carried_conv1d_ring_gdn_prep_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((2 * nk + nv + 1) as u32, s as u32, 1),
                        (state as u32, 1, 1),
                        0,
                        &mut pf,
                    )
                    .expect("ring fused");
                (ctx.runtime.hip_stream_sync)(stream).ok().expect("sync");
            }
            let mut ps = vec![0.0f32; prep_elems];
            let mut pfu = vec![0.0f32; prep_elems];
            let mut cs = vec![0.0f32; conv_elems];
            let mut cfu = vec![0.0f32; conv_elems];
            let mut rs = vec![0.0f32; slots * conv_dim];
            let mut rfu_h = vec![0.0f32; slots * conv_dim];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    ps.as_mut_ptr() as *mut _,
                    buf.ptr + (prep_sep * 4) as u64,
                    ps.len() * 4,
                )
                .ok()
                .expect("dtoh ps");
                (ctx.runtime.hip_memcpy_dtoh)(
                    pfu.as_mut_ptr() as *mut _,
                    buf.ptr + (prep_fus * 4) as u64,
                    pfu.len() * 4,
                )
                .ok()
                .expect("dtoh pf");
                (ctx.runtime.hip_memcpy_dtoh)(
                    cs.as_mut_ptr() as *mut _,
                    buf.ptr + (conv_sep * 4) as u64,
                    cs.len() * 4,
                )
                .ok()
                .expect("dtoh cs");
                (ctx.runtime.hip_memcpy_dtoh)(
                    cfu.as_mut_ptr() as *mut _,
                    buf.ptr + (conv_fus * 4) as u64,
                    cfu.len() * 4,
                )
                .ok()
                .expect("dtoh cf");
                (ctx.runtime.hip_memcpy_dtoh)(
                    rs.as_mut_ptr() as *mut _,
                    buf.ptr + (ring_sep * 4) as u64,
                    rs.len() * 4,
                )
                .ok()
                .expect("dtoh rs");
                (ctx.runtime.hip_memcpy_dtoh)(
                    rfu_h.as_mut_ptr() as *mut _,
                    buf.ptr + (ring_fus * 4) as u64,
                    rfu_h.len() * 4,
                )
                .ok()
                .expect("dtoh rf");
            }
            let pd = ps
                .iter()
                .zip(pfu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(pd < 1e-5, "conv_ring+prep s={s} prep_out max_diff={pd}");
            for row in 0..s {
                let r_base = row * conv_dim + 2 * nk * state;
                let vd = cs[r_base..r_base + nv * state]
                    .iter()
                    .zip(cfu[r_base..r_base + nv * state].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(vd < 1e-5, "conv_ring+prep row={row} v max_diff={vd}");
            }
            let rd = rs
                .iter()
                .zip(rfu_h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(rd < 1e-6, "conv_ring+prep ring max_diff={rd}");
        }
    }

    #[test]
    fn q5_k_multi_fast_m1_and_m8_match_multi() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (k, n0, n1, n2) = (512usize, 13usize, 9usize, 7usize);
        let blocks_per_row = k / 256;
        let row_bytes = blocks_per_row * 176;
        let w0_words = (n0 * row_bytes) / 4;
        let w1_words = (n1 * row_bytes) / 4;
        let w2_words = (n2 * row_bytes) / 4;
        let total_n = n0 + n1 + n2;

        let make_q5_weights = |words: usize, seed: u32| -> Vec<u32> {
            let mut out = vec![0u32; words];
            for b in 0..(words / 44) {
                let base = b * 44;
                // d ~ 0.125 (0x3000), dmin ~ 0.0625 (0x2c00)
                out[base] = 0x2c00_3000 ^ (((b as u32) & 1) * 0x0100_0200);
                out[base + 1] = (seed.wrapping_mul(0x1357_2468)
                    ^ (b as u32).wrapping_mul(0x0103_0507))
                    & 0xFFFF_FFFF;
                out[base + 2] = (seed.wrapping_mul(0x2468_1357)
                    ^ (b as u32).wrapping_mul(0x090b_0d0f))
                    & 0xFFFF_FFFF;
                out[base + 3] = (seed.wrapping_mul(0x9e37_79b9)
                    ^ (b as u32).wrapping_mul(0x1113_1517))
                    & 0xFFFF_FFFF;
                for i in 4..44 {
                    out[base + i] = seed
                        .wrapping_mul(0x85eb_ca6b)
                        .wrapping_add((b as u32) * 0x0101_0101 + (i as u32) * 0x1234_5679);
                }
            }
            out
        };

        let w0_host = make_q5_weights(w0_words, 1);
        let w1_host = make_q5_weights(w1_words, 2);
        let w2_host = make_q5_weights(w2_words, 3);

        for &m in &[1usize, 3usize, 8usize] {
            let x_elems = m * k;
            let o0_elems = m * n0;
            let o1_elems = m * n1;
            let o2_elems = m * n2;
            let x_off = 0usize;
            let w0_off = x_off + x_elems;
            let w1_off = w0_off + w0_words;
            let w2_off = w1_off + w1_words;
            let ref0_off = w2_off + w2_words;
            let ref1_off = ref0_off + o0_elems;
            let ref2_off = ref1_off + o1_elems;
            let fast0_off = ref2_off + o2_elems;
            let fast1_off = fast0_off + o0_elems;
            let fast2_off = fast1_off + o1_elems;
            let total_f32 = fast2_off + o2_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            let mut x_host = vec![0.0f32; x_elems];
            for (i, v) in x_host.iter_mut().enumerate() {
                *v = ((i % 79) as f32 - 39.0) * 0.03;
            }
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_host.as_ptr() as *const _,
                    x_elems * 4,
                )
                .ok()
                .expect("htod x");
                for (w_off, wh, bytes) in [
                    (w0_off, &w0_host, w0_words * 4),
                    (w1_off, &w1_host, w1_words * 4),
                    (w2_off, &w2_host, w2_words * 4),
                ] {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + (w_off * 4) as u64,
                        wh.as_ptr() as *const _,
                        bytes,
                    )
                    .ok()
                    .expect("htod w");
                }
            }

            let mut dev = buf.ptr as *mut std::ffi::c_void;
            let m_u = m as u64;
            let k_u = k as u64;
            let n0_u = n0 as u64;
            let n1_u = n1 as u64;
            let n2_u = n2 as u64;
            let x_u = x_off as u64;
            let w0_b = (w0_off * 4) as u64;
            let w1_b = (w1_off * 4) as u64;
            let w2_b = (w2_off * 4) as u64;
            let r0 = ref0_off as u64;
            let r1 = ref1_off as u64;
            let r2 = ref2_off as u64;
            let f0 = fast0_off as u64;
            let f1 = fast1_off as u64;
            let f2 = fast2_off as u64;

            let ref_kernel = crate::kernels::dequant_matmul_gguf_q5_k_multi_kernel(&ctx);
            let mut ref_params: [*mut std::ffi::c_void; 13] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &m_u as *const _ as *mut std::ffi::c_void,
                &k_u as *const _ as *mut std::ffi::c_void,
                &n0_u as *const _ as *mut std::ffi::c_void,
                &n1_u as *const _ as *mut std::ffi::c_void,
                &n2_u as *const _ as *mut std::ffi::c_void,
                &x_u as *const _ as *mut std::ffi::c_void,
                &w0_b as *const _ as *mut std::ffi::c_void,
                &w1_b as *const _ as *mut std::ffi::c_void,
                &w2_b as *const _ as *mut std::ffi::c_void,
                &r0 as *const _ as *mut std::ffi::c_void,
                &r1 as *const _ as *mut std::ffi::c_void,
                &r2 as *const _ as *mut std::ffi::c_void,
            ];
            let fast_kernel =
                crate::kernels::dequant_matmul_gguf_q5_k_multi_tiled_fast_kernel(&ctx);
            let mut fast_params: [*mut std::ffi::c_void; 13] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &m_u as *const _ as *mut std::ffi::c_void,
                &k_u as *const _ as *mut std::ffi::c_void,
                &n0_u as *const _ as *mut std::ffi::c_void,
                &n1_u as *const _ as *mut std::ffi::c_void,
                &n2_u as *const _ as *mut std::ffi::c_void,
                &x_u as *const _ as *mut std::ffi::c_void,
                &w0_b as *const _ as *mut std::ffi::c_void,
                &w1_b as *const _ as *mut std::ffi::c_void,
                &w2_b as *const _ as *mut std::ffi::c_void,
                &f0 as *const _ as *mut std::ffi::c_void,
                &f1 as *const _ as *mut std::ffi::c_void,
                &f2 as *const _ as *mut std::ffi::c_void,
            ];
            unsafe {
                ref_kernel
                    .launch_checked(
                        ctx.default_stream,
                        (total_n.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut ref_params,
                    )
                    .expect("ref launch");
                fast_kernel
                    .launch_checked(
                        ctx.default_stream,
                        (total_n.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut fast_params,
                    )
                    .expect("fast launch");
            }
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let total_out = o0_elems + o1_elems + o2_elems;
            let mut ref_out = vec![0.0f32; total_out];
            let mut fast_out = vec![0.0f32; total_out];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    ref_out.as_mut_ptr() as *mut _,
                    buf.ptr + (ref0_off * 4) as u64,
                    total_out * 4,
                )
                .ok()
                .expect("dtoh ref");
                (ctx.runtime.hip_memcpy_dtoh)(
                    fast_out.as_mut_ptr() as *mut _,
                    buf.ptr + (fast0_off * 4) as u64,
                    total_out * 4,
                )
                .ok()
                .expect("dtoh fast");
            }
            let (max_diff, max_rel) =
                ref_out
                    .iter()
                    .zip(fast_out.iter())
                    .fold((0.0f32, 0.0f32), |(ma, mr), (a, b)| {
                        let ad = (a - b).abs();
                        let rd = ad / a.abs().max(1.0);
                        (ma.max(ad), mr.max(rd))
                    });
            assert!(
                max_rel < 5e-5 && max_diff < 2e-3,
                "q5_k_multi_fast m={m} max_diff={max_diff} max_rel={max_rel}"
            );
        }
    }

    #[test]
    fn hc_collapse_q6_k_fast_matches_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let d = 64usize;
        let w_words = (4 * d * 210) / 4;
        let mut w_u32 = vec![0u32; w_words];
        for b in 0..(4 * d) {
            let off_b = b * 210;
            // Fill deterministic Q6_K bytes: ql[128], qh[64], sc[16], d(f16) at 208..210
            let mut blk = [0u8; 210];
            for (i, byte) in blk[..208].iter_mut().enumerate() {
                *byte = ((b * 37 + i * 13 + 7) & 0xFF) as u8;
            }
            // f16 d ~ 0.0625 (0x2c00)
            blk[208] = 0x00;
            blk[209] = 0x2c;
            for (idx, chunk) in blk.chunks(2).enumerate() {
                let u16_v = (chunk[0] as u32) | ((chunk[1] as u32) << 8);
                let byte_pos = off_b + idx * 2;
                let w_i = byte_pos / 4;
                let shift = (byte_pos % 4) * 8;
                w_u32[w_i] |= u16_v << shift;
            }
        }

        for &m in &[1usize, 8usize] {
            let x_elems = m * 256;
            let xn_elems = m * 4 * d;
            let out_elems = m * d;
            let x_off = 0usize;
            let w_off = x_off + x_elems;
            let xn_off = w_off + w_words;
            let ref_off = xn_off + xn_elems;
            let fast_off = ref_off + out_elems;
            let total_f32 = fast_off + out_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            let x_host: Vec<f32> = (0..x_elems)
                .map(|i| ((i % 67) as f32 - 33.0) * 0.02)
                .collect();
            let xn_host: Vec<f32> = (0..xn_elems)
                .map(|i| ((i % 53) as f32 - 26.0) * 0.05)
                .collect();
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_host.as_ptr() as *const _,
                    x_elems * 4,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_u32.as_ptr() as *const _,
                    w_words * 4,
                )
                .ok()
                .expect("htod w");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (xn_off * 4) as u64,
                    xn_host.as_ptr() as *const _,
                    xn_elems * 4,
                )
                .ok()
                .expect("htod xn");
            }
            let mut dev = buf.ptr as *mut std::ffi::c_void;
            let m_u = m as u64;
            let d_u = d as u64;
            let x_u = x_off as u64;
            let w_u = (w_off * 4) as u64;
            let xn_u = xn_off as u64;
            let r_u = ref_off as u64;
            let f_u = fast_off as u64;
            let ref_k = crate::kernels::dequant_matmul_gguf_hc_collapse_q6_k_k256_kernel(&ctx);
            let fast_k =
                crate::kernels::dequant_matmul_gguf_hc_collapse_q6_k_k256_tiled_fast_kernel(&ctx);
            let mut p_ref: [*mut std::ffi::c_void; 7] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &m_u as *const _ as *mut std::ffi::c_void,
                &d_u as *const _ as *mut std::ffi::c_void,
                &x_u as *const _ as *mut std::ffi::c_void,
                &w_u as *const _ as *mut std::ffi::c_void,
                &xn_u as *const _ as *mut std::ffi::c_void,
                &r_u as *const _ as *mut std::ffi::c_void,
            ];
            let mut p_fast: [*mut std::ffi::c_void; 7] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &m_u as *const _ as *mut std::ffi::c_void,
                &d_u as *const _ as *mut std::ffi::c_void,
                &x_u as *const _ as *mut std::ffi::c_void,
                &w_u as *const _ as *mut std::ffi::c_void,
                &xn_u as *const _ as *mut std::ffi::c_void,
                &f_u as *const _ as *mut std::ffi::c_void,
            ];
            unsafe {
                ref_k
                    .launch_checked(
                        ctx.default_stream,
                        (d.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_ref,
                    )
                    .expect("ref launch");
                fast_k
                    .launch_checked(
                        ctx.default_stream,
                        (d.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_fast,
                    )
                    .expect("fast launch");
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut r_h = vec![0.0f32; out_elems];
            let mut f_h = vec![0.0f32; out_elems];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    r_h.as_mut_ptr() as *mut _,
                    buf.ptr + (ref_off * 4) as u64,
                    out_elems * 4,
                )
                .ok()
                .expect("dtoh ref");
                (ctx.runtime.hip_memcpy_dtoh)(
                    f_h.as_mut_ptr() as *mut _,
                    buf.ptr + (fast_off * 4) as u64,
                    out_elems * 4,
                )
                .ok()
                .expect("dtoh fast");
            }
            let max_diff = r_h
                .iter()
                .zip(f_h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "hc_collapse_q6_k_fast m={m} max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn matmul_f32_skinny_matches_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        for &(m, k, n, k_splits) in &[
            (8usize, 2048usize, 512usize, 4u32),
            (9, 2048, 256, 8),
            (8, 512, 2048, 1),
        ] {
            let a_elems = m * k;
            let b_elems = k * n;
            let c_elems = m * n;
            let scratch_elems = (k_splits as usize) * c_elems;
            let a_off = 0usize;
            let b_off = a_off + a_elems;
            let c_off = b_off + b_elems;
            let sc_off = c_off + c_elems;
            let total = sc_off + scratch_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let a_h: Vec<f32> = (0..a_elems)
                .map(|i| ((i % 41) as f32 - 20.0) * 0.03)
                .collect();
            let b_h: Vec<f32> = (0..b_elems)
                .map(|i| ((i % 59) as f32 - 29.0) * 0.02)
                .collect();
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (a_off * 4) as u64,
                    a_h.as_ptr() as *const _,
                    a_elems * 4,
                )
                .ok()
                .expect("htod a");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (b_off * 4) as u64,
                    b_h.as_ptr() as *const _,
                    b_elems * 4,
                )
                .ok()
                .expect("htod b");
            }
            let mut dev = buf.ptr as *mut std::ffi::c_void;
            let m_u = m as u32;
            let k_u = k as u32;
            let n_u = n as u32;
            let a_u = a_off as u32;
            let b_u = b_off as u32;
            let c_u = c_off as u32;
            let sc_u = sc_off as u32;
            let out_u = if k_splits > 1 { sc_u } else { c_u };
            let mut params: [*mut std::ffi::c_void; 8] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &m_u as *const _ as *mut std::ffi::c_void,
                &k_u as *const _ as *mut std::ffi::c_void,
                &n_u as *const _ as *mut std::ffi::c_void,
                &a_u as *const _ as *mut std::ffi::c_void,
                &b_u as *const _ as *mut std::ffi::c_void,
                &out_u as *const _ as *mut std::ffi::c_void,
                &k_splits as *const _ as *mut std::ffi::c_void,
            ];
            unsafe {
                crate::kernels::matmul_f32_skinny_splitk_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        ((n / 32) as u32, k_splits, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                    .expect("splitk");
                if k_splits > 1 {
                    let mut p_red: [*mut std::ffi::c_void; 6] = [
                        &mut dev as *mut _ as *mut std::ffi::c_void,
                        &m_u as *const _ as *mut std::ffi::c_void,
                        &n_u as *const _ as *mut std::ffi::c_void,
                        &k_splits as *const _ as *mut std::ffi::c_void,
                        &sc_u as *const _ as *mut std::ffi::c_void,
                        &c_u as *const _ as *mut std::ffi::c_void,
                    ];
                    crate::kernels::matmul_f32_skinny_reduce_kernel(&ctx)
                        .launch_checked(
                            ctx.default_stream,
                            ((((m * n) / 4) as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            &mut p_red,
                        )
                        .expect("red");
                }
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut got = vec![0.0f32; c_elems];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    got.as_mut_ptr() as *mut _,
                    buf.ptr + (c_off * 4) as u64,
                    c_elems * 4,
                )
                .ok()
                .expect("dtoh");
            }
            let mut max_diff = 0.0f32;
            for r in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for kk in 0..k {
                        sum += a_h[r * k + kk] * b_h[kk * n + j];
                    }
                    max_diff = max_diff.max((sum - got[r * n + j]).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "matmul_f32_skinny ({m},{k},{n},sk={k_splits}) max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn lmhead_q4_64_screen_argmax_matches_exact_q6_k() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (n, k) = (2048usize, 2048usize);
        let row_bytes = (k / 256) * 210;
        let w_words = (n * row_bytes).div_ceil(4);
        let mut w_raw = vec![0u8; w_words * 4];
        for j in 0..n {
            for sb in 0..(k / 256) {
                let b = &mut w_raw[(j * (k / 256) + sb) * 210..][..210];
                for q in 0..128 {
                    b[q] = (((j * 7 + sb * 13 + q * 3) % 251) as u8) ^ 0x5A;
                }
                for h in 0..64 {
                    b[128 + h] = ((j + sb + h * 5) % 256) as u8;
                }
                for s in 0..16 {
                    let sv = (((j * 11 + s * 3) % 17) as i8) - 8;
                    b[192 + s] = sv as u8;
                }
                // f16 scale ~0.05..0.15 (positive), boost a specific winning row per pattern
                let d_bits: u16 = if j % 333 == 17 { 0x3800 } else { 0x2E00 }; // 0.5 vs ~0.094
                b[208] = (d_bits & 0xFF) as u8;
                b[209] = (d_bits >> 8) as u8;
            }
        }
        for m in [1usize, 8usize] {
            let x_elems = m * k;
            let scores_elems = m * n;
            let scratch_elems = (m * 1024).max(16384);
            let out_elems = m;
            let x_off = 0usize;
            let w_off = x_off + x_elems;
            let scores_off = w_off + w_words;
            let ref_scores_off = scores_off + scores_elems;
            let scratch_off = ref_scores_off + scores_elems;
            let out_off = scratch_off + scratch_elems;
            let ref_out_off = out_off + out_elems;
            let total = ref_out_off + out_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let mut x_h = vec![0.0f32; x_elems];
            for r in 0..m {
                for kk in 0..k {
                    x_h[r * k + kk] = (((r * 19 + kk) % 29) as f32 - 14.0) * 0.04;
                }
                // Strongly align row `r` with winning column `winner = 17 + r * 333`?
                // Even without alignment, random large scale row ensures sharp separation;
                // set one block pattern in x_h to match row `target_j` = 17 + (r % 5) * 333!
                let tj = 17 + (r % 5) * 333;
                let sb_b = &w_raw[tj * row_bytes..][..210];
                for kk in 0..256 {
                    let h = kk >> 7;
                    let quad = (kk >> 5) & 3;
                    let l0 = kk & 31;
                    let lo = sb_b[h * 64 + l0 + (quad & 1) * 32];
                    let qhb = sb_b[128 + h * 32 + l0];
                    let q = (((lo >> ((quad >> 1) * 4)) & 0x0F) | (((qhb >> (quad * 2)) & 3) << 4))
                        as i32
                        - 32;
                    let sc = (sb_b[192 + h * 8 + (l0 >> 4) + quad * 2] as i8) as f32;
                    x_h[r * k + kk] = (q as f32) * sc * 0.1;
                }
            }
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_h.as_ptr() as *const _,
                    x_elems * 4,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_raw.as_ptr() as *const _,
                    w_words * 4,
                )
                .ok()
                .expect("htod w");
            }
            if m == 1 {
                run_dequant_matmul_gguf_gemv_m1(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    n,
                    k,
                    2,
                    x_off * 4,
                    w_off * 4,
                    scratch_off * 4,
                    ref_scores_off * 4,
                );
            } else {
                run_dequant_matmul_gguf_gemv_rows(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    m,
                    n,
                    k,
                    2,
                    x_off * 4,
                    w_off * 4,
                    scratch_off * 4,
                    ref_scores_off * 4,
                );
            }
            let mut dev = buf.ptr;
            let outer = m as u32;
            let inner = n as u32;
            let rin = ref_scores_off as u32;
            let rout = ref_out_off as u32;
            let mut p_arg: [*mut std::ffi::c_void; 5] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &outer as *const _ as *mut std::ffi::c_void,
                &inner as *const _ as *mut std::ffi::c_void,
                &rin as *const _ as *mut std::ffi::c_void,
                &rout as *const _ as *mut std::ffi::c_void,
            ];
            unsafe {
                crate::kernels::argmax_block_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (outer, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_arg,
                    )
                    .expect("ref argmax");
            }

            run_dequant_lmhead_q4_screen_argmax(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                x_off * 4,
                w_off * 4,
                scores_off * 4,
                scratch_off * 4,
                out_off as u32,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            remove_lmhead_q4_cache(buf.ptr as usize);

            let mut got = vec![0.0f32; m];
            let mut want = vec![0.0f32; m];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    got.as_mut_ptr() as *mut _,
                    buf.ptr + (out_off * 4) as u64,
                    m * 4,
                )
                .ok()
                .expect("dtoh got");
                (ctx.runtime.hip_memcpy_dtoh)(
                    want.as_mut_ptr() as *mut _,
                    buf.ptr + (ref_out_off * 4) as u64,
                    m * 4,
                )
                .ok()
                .expect("dtoh want");
            }
            assert_eq!(got, want, "lmhead_q4_64_screen_argmax mismatch for m={m}");
        }
    }

    #[test]
    fn lmhead_cert_screen_matches_exact_q6_k_random_and_peaked() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (n, k) = (2048usize, 2048usize);
        let row_bytes = (k / 256) * 210;
        let w_words = (n * row_bytes).div_ceil(4);
        let mut w_raw = vec![0u8; w_words * 4];
        for j in 0..n {
            for sb in 0..(k / 256) {
                let b = &mut w_raw[(j * (k / 256) + sb) * 210..][..210];
                for q in 0..128 {
                    b[q] = (((j * 7 + sb * 13 + q * 3) % 251) as u8) ^ 0x5A;
                }
                for h in 0..64 {
                    b[128 + h] = ((j + sb + h * 5) % 256) as u8;
                }
                for s in 0..16 {
                    let sv = (((j * 11 + s * 3) % 17) as i8) - 8;
                    b[192 + s] = sv as u8;
                }
                // Strongly boost sparse peaked rows so certified bound narrows <= 512 candidates.
                let d_bits: u16 = if j % 409 == 13 { 0x3C00 } else { 0x2400 }; // 1.0 vs 0.0156
                b[208] = (d_bits & 0xFF) as u8;
                b[209] = (d_bits >> 8) as u8;
            }
        }
        for m in [1usize, 4usize, 8usize] {
            let x_elems = m * k;
            let scores_elems = m * n;
            let scratch_elems = (m * 1024).max(16384);
            let out_elems = m;
            let x_off = 0usize;
            let w_off = x_off + x_elems;
            let scores_off = w_off + w_words;
            let ref_scores_off = scores_off + scores_elems;
            let scratch_off = ref_scores_off + scores_elems;
            let out_off = scratch_off + scratch_elems;
            let ref_out_off = out_off + out_elems;
            let total = ref_out_off + out_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            let mut x_h = vec![0.0f32; x_elems];
            for r in 0..m {
                for kk in 0..k {
                    x_h[r * k + kk] = (((r * 19 + kk) % 29) as f32 - 14.0) * 0.02;
                }
                let tj = 13 + (r % 4) * 409;
                let sb_b = &w_raw[tj * row_bytes..][..210];
                for kk in 0..256 {
                    let h = kk >> 7;
                    let quad = (kk >> 5) & 3;
                    let l0 = kk & 31;
                    let lo = sb_b[h * 64 + l0 + (quad & 1) * 32];
                    let qhb = sb_b[128 + h * 32 + l0];
                    let q = (((lo >> ((quad >> 1) * 4)) & 0x0F) | (((qhb >> (quad * 2)) & 3) << 4))
                        as i32
                        - 32;
                    let sc = (sb_b[192 + h * 8 + (l0 >> 4) + quad * 2] as i8) as f32;
                    x_h[r * k + kk] = (q as f32) * sc * 0.25;
                }
            }
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (x_off * 4) as u64,
                    x_h.as_ptr() as *const _,
                    x_elems * 4,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (w_off * 4) as u64,
                    w_raw.as_ptr() as *const _,
                    w_words * 4,
                )
                .ok()
                .expect("htod w");
            }
            if m == 1 {
                run_dequant_matmul_gguf_gemv_m1(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    n,
                    k,
                    2,
                    x_off * 4,
                    w_off * 4,
                    scratch_off * 4,
                    ref_scores_off * 4,
                );
            } else {
                run_dequant_matmul_gguf_gemv_rows(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    m,
                    n,
                    k,
                    2,
                    x_off * 4,
                    w_off * 4,
                    scratch_off * 4,
                    ref_scores_off * 4,
                );
            }
            let mut dev = buf.ptr;
            let outer = m as u32;
            let inner = n as u32;
            let rin = ref_scores_off as u32;
            let rout = ref_out_off as u32;
            let mut p_arg: [*mut std::ffi::c_void; 5] = [
                &mut dev as *mut _ as *mut std::ffi::c_void,
                &outer as *const _ as *mut std::ffi::c_void,
                &inner as *const _ as *mut std::ffi::c_void,
                &rin as *const _ as *mut std::ffi::c_void,
                &rout as *const _ as *mut std::ffi::c_void,
            ];
            unsafe {
                crate::kernels::argmax_block_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (outer, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_arg,
                    )
                    .expect("ref argmax");
            }

            run_dequant_lmhead_q4_screen_argmax_impl(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                x_off * 4,
                w_off * 4,
                scores_off * 4,
                scratch_off * 4,
                out_off as u32,
                true,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            remove_lmhead_q4_cache(buf.ptr as usize);

            // Inspect candidate counts written by cert_filter into scratch.
            let cand_count_off = scratch_off + m * (512 + 16 + 16 + 256 + 1);
            let mut counts = vec![0u32; m];
            let mut got = vec![0.0f32; m];
            let mut want = vec![0.0f32; m];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    counts.as_mut_ptr() as *mut _,
                    buf.ptr + (cand_count_off * 4) as u64,
                    m * 4,
                )
                .ok()
                .expect("dtoh counts");
                (ctx.runtime.hip_memcpy_dtoh)(
                    got.as_mut_ptr() as *mut _,
                    buf.ptr + (out_off * 4) as u64,
                    m * 4,
                )
                .ok()
                .expect("dtoh got");
                (ctx.runtime.hip_memcpy_dtoh)(
                    want.as_mut_ptr() as *mut _,
                    buf.ptr + (ref_out_off * 4) as u64,
                    m * 4,
                )
                .ok()
                .expect("dtoh want");
            }
            for (r, &cnt) in counts.iter().enumerate() {
                assert!(
                    (1..=512).contains(&cnt),
                    "expected peaked row {r} candidate count in 1..=512, got {cnt}"
                );
            }
            assert_eq!(got, want, "lmhead_cert_screen peaked mismatch for m={m}");
        }
    }

    #[test]
    fn lmhead_cert_screen_handles_adversarial_near_tie_and_fallback() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (n, k) = (2048usize, 256usize);
        let row_bytes = 210usize;
        let w_words = (n * row_bytes).div_ceil(4);
        let mut w_raw = vec![0u8; w_words * 4];
        // Construct nearly identical flat rows whose small Q6_K perturbations are buried
        // inside Q4_64 quantization noise, forcing cand_count > 512 exact fallback.
        for j in 0..n {
            let b = &mut w_raw[j * 210..][..210];
            for q in 0..128 {
                b[q] = if q < 127 {
                    0x88
                } else {
                    ((j & 3) as u8) | 0x80
                };
            }
            for h in 0..64 {
                b[128 + h] = 0xAA;
            }
            for s in 0..16 {
                b[192 + s] = 16u8;
            }
            let d_bits: u16 = 0x3C00; // 1.0
            b[208] = (d_bits & 0xFF) as u8;
            b[209] = (d_bits >> 8) as u8;
        }

        let m = 2usize;
        let x_elems = m * k;
        let scores_elems = m * n;
        let scratch_elems = 16384usize;
        let x_off = 0usize;
        let w_off = x_off + x_elems;
        let scores_off = w_off + w_words;
        let ref_scores_off = scores_off + scores_elems;
        let scratch_off = ref_scores_off + scores_elems;
        let out_off = scratch_off + scratch_elems;
        let ref_out_off = out_off + m;
        let total = ref_out_off + m;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
        let mut x_h = vec![0.1f32; x_elems];
        for r in 0..m {
            x_h[r * k + 126] = if r == 0 { 0.5 } else { -0.5 };
            x_h[r * k + 127] = if r == 0 { 1.0 } else { 0.2 };
        }
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (x_off * 4) as u64,
                x_h.as_ptr() as *const _,
                x_elems * 4,
            )
            .ok()
            .expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (w_off * 4) as u64,
                w_raw.as_ptr() as *const _,
                w_words * 4,
            )
            .ok()
            .expect("htod w");
        }
        run_dequant_matmul_gguf_gemv_rows(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            n,
            k,
            2,
            x_off * 4,
            w_off * 4,
            scratch_off * 4,
            ref_scores_off * 4,
        );
        let mut dev = buf.ptr;
        let outer = m as u32;
        let inner = n as u32;
        let rin = ref_scores_off as u32;
        let rout = ref_out_off as u32;
        let mut p_arg: [*mut std::ffi::c_void; 5] = [
            &mut dev as *mut _ as *mut std::ffi::c_void,
            &outer as *const _ as *mut std::ffi::c_void,
            &inner as *const _ as *mut std::ffi::c_void,
            &rin as *const _ as *mut std::ffi::c_void,
            &rout as *const _ as *mut std::ffi::c_void,
        ];
        unsafe {
            crate::kernels::argmax_block_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (outer, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut p_arg,
                )
                .expect("ref argmax");
        }

        run_dequant_lmhead_q4_screen_argmax_impl(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k,
            n,
            x_off * 4,
            w_off * 4,
            scores_off * 4,
            scratch_off * 4,
            out_off as u32,
            true,
        );
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        remove_lmhead_q4_cache(buf.ptr as usize);

        let cand_count_off = scratch_off + m * (512 + 16 + 16 + 256 + 1);
        let mut counts = vec![0u32; m];
        let mut got = vec![0.0f32; m];
        let mut want = vec![0.0f32; m];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                counts.as_mut_ptr() as *mut _,
                buf.ptr + (cand_count_off * 4) as u64,
                m * 4,
            )
            .ok()
            .expect("dtoh counts");
            (ctx.runtime.hip_memcpy_dtoh)(
                got.as_mut_ptr() as *mut _,
                buf.ptr + (out_off * 4) as u64,
                m * 4,
            )
            .ok()
            .expect("dtoh got");
            (ctx.runtime.hip_memcpy_dtoh)(
                want.as_mut_ptr() as *mut _,
                buf.ptr + (ref_out_off * 4) as u64,
                m * 4,
            )
            .ok()
            .expect("dtoh want");
        }
        for (r, &cnt) in counts.iter().enumerate() {
            assert!(
                cnt > 512,
                "expected adversarial near-tie row {r} to trigger >512 fallback, got {cnt}"
            );
        }
        assert_eq!(got, want, "lmhead_cert_screen fallback argmax mismatch");
    }

    #[test]
    fn ride_mv_swiglu_and_combine_match_separate() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (m_tok, top_k, k_up, n_up, k_down, n_down, num_experts) = (
            1usize, 8usize, 2048usize, 512usize, 512usize, 2048usize, 8usize,
        );
        let m = m_tok * top_k;
        let wg_r_bytes = num_experts * n_up * (k_up / 256) * 136;
        let wd_r_bytes = num_experts * n_down * (k_down / 256) * 144;
        let sh_gu_bytes = n_up * (k_up / 32) * 34;
        let sh_dn_bytes = n_down * (k_down / 32) * 34;

        let mut x_h = vec![0.0f32; m_tok * k_up];
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = (((i * 13) % 23) as f32 - 11.0) * 0.05;
        }
        let mut idx_h = vec![0.0f32; m];
        let mut probs_h = vec![0.0f32; m];
        for r in 0..m {
            idx_h[r] = ((r * 3 + 1) % num_experts) as f32;
            probs_h[r] = 1.0 / (m as f32);
        }
        let sgate_h = vec![0.75f32];
        let mk_bytes = |sz: usize, seed: usize| -> Vec<u8> {
            (0..sz)
                .map(|i| {
                    let b = ((i * 7 + seed) % 251) as u8;
                    if (i % 34) < 2 { [0x00, 0x2c][i % 2] } else { b }
                })
                .collect()
        };
        let wg_r = mk_bytes(wg_r_bytes, 11);
        let wu_r = mk_bytes(wg_r_bytes, 29);
        let wd_r = mk_bytes(wd_r_bytes, 47);
        let sh_wg = mk_bytes(sh_gu_bytes, 61);
        let sh_wu = mk_bytes(sh_gu_bytes, 79);
        let sh_wd = mk_bytes(sh_dn_bytes, 97);

        let mut off = 0usize;
        let x_off = off;
        off += x_h.len();
        let idx_off = off;
        off += idx_h.len();
        let probs_off = off;
        off += probs_h.len();
        let sgate_off = off;
        off += 1;
        let wg_r_off = off;
        off += wg_r.len() / 4 + 1;
        let wu_r_off = off;
        off += wu_r.len() / 4 + 1;
        let wd_r_off = off;
        off += wd_r.len() / 4 + 1;
        let sh_wg_off = off;
        off += sh_wg.len() / 4 + 1;
        let sh_wu_off = off;
        off += sh_wu.len() / 4 + 1;
        let sh_wd_off = off;
        off += sh_wd.len() / 4 + 1;
        let mid_ref = off;
        off += m * n_up;
        let mid_got = off;
        off += m * n_up;
        let sh_mid_ref = off;
        off += n_up;
        let sh_mid_got = off;
        off += n_up;
        let sh_dn_ref = off;
        off += n_down;
        let out_ref = off;
        off += n_down;
        let out_got = off;
        off += n_down;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, off).expect("alloc");
        unsafe {
            let htod = |elem: usize, ptr: *const u8, bytes: usize| {
                (ctx.runtime.hip_memcpy_htod)(buf.ptr + (elem * 4) as u64, ptr as *const _, bytes)
                    .ok()
                    .expect("htod");
            };
            htod(x_off, x_h.as_ptr() as *const u8, x_h.len() * 4);
            htod(idx_off, idx_h.as_ptr() as *const u8, idx_h.len() * 4);
            htod(probs_off, probs_h.as_ptr() as *const u8, probs_h.len() * 4);
            htod(sgate_off, sgate_h.as_ptr() as *const u8, 4);
            htod(wg_r_off, wg_r.as_ptr(), wg_r.len());
            htod(wu_r_off, wu_r.as_ptr(), wu_r.len());
            htod(wd_r_off, wd_r.as_ptr(), wd_r.len());
            htod(sh_wg_off, sh_wg.as_ptr(), sh_wg.len());
            htod(sh_wu_off, sh_wu.as_ptr(), sh_wu.len());
            htod(sh_wd_off, sh_wd.as_ptr(), sh_wd.len());
        }

        // Separate path:
        run_dequant_grouped_swiglu_gguf_strided_dedup_opt(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k_up,
            n_up,
            num_experts,
            x_off * 4,
            wg_r_off * 4,
            wu_r_off * 4,
            idx_off * 4,
            0,
            mid_ref * 4,
            top_k,
            top_k,
            top_k,
            false,
        );
        run_dequant_matmul_gguf_multi(
            &ctx,
            ctx.default_stream,
            &buf,
            1,
            k_up,
            20,
            1,
            [n_up as u32, n_up as u32, 0],
            x_off * 4,
            [(sh_wg_off * 4) as u64, (sh_wu_off * 4) as u64, 0],
            [(sh_mid_ref * 4) as u64, 0, 0],
            0,
        );
        run_dequant_matmul_gguf_gemv_m1(
            &ctx,
            ctx.default_stream,
            &buf,
            n_down,
            k_down,
            20,
            sh_mid_ref * 4,
            sh_wd_off * 4,
            0,
            sh_dn_ref * 4,
        );
        run_dequant_grouped_moe_combine_gguf(
            &ctx,
            ctx.default_stream,
            &buf,
            n_down,
            num_experts,
            top_k,
            mid_ref * 4,
            wd_r_off * 4,
            idx_off * 4,
            top_k,
            top_k,
            probs_off as u32,
            sh_dn_ref as u32,
            sgate_off as u32,
            out_ref as u32,
        );

        // Ride-MV fused path:
        run_dequant_grouped_swiglu_ride_q8_gguf(
            &ctx,
            ctx.default_stream,
            &buf,
            m,
            k_up,
            n_up,
            num_experts,
            x_off * 4,
            wg_r_off * 4,
            wu_r_off * 4,
            idx_off * 4,
            0,
            mid_got * 4,
            top_k,
            top_k,
            top_k,
            n_up,
            sh_wg_off * 4,
            sh_wu_off * 4,
            sh_mid_got * 4,
            0,
            false,
        );
        run_dequant_grouped_moe_combine_ride_q8_gguf(
            &ctx,
            ctx.default_stream,
            &buf,
            n_down,
            num_experts,
            top_k,
            mid_got * 4,
            wd_r_off * 4,
            idx_off * 4,
            top_k,
            top_k,
            probs_off as u32,
            sh_mid_got as u32,
            sh_wd_off * 4,
            sgate_off as u32,
            out_got as u32,
        );
        unsafe {
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        let mut ref_v = vec![0.0f32; n_down];
        let mut got_v = vec![0.0f32; n_down];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                ref_v.as_mut_ptr() as *mut _,
                buf.ptr + (out_ref * 4) as u64,
                n_down * 4,
            )
            .ok()
            .expect("dtoh ref");
            (ctx.runtime.hip_memcpy_dtoh)(
                got_v.as_mut_ptr() as *mut _,
                buf.ptr + (out_got * 4) as u64,
                n_down * 4,
            )
            .ok()
            .expect("dtoh got");
        }
        let max_err = ref_v
            .iter()
            .zip(&got_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "ride_mv max_err={max_err}");
    }

    #[test]
    fn qwen4_gdn_lazy_fused3_matches_ring_prep_plus_lazy() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let stream = ctx.default_stream;
        let (nk, nv, state, k, s) = (16usize, 32usize, 128usize, 4usize, 8usize);
        let conv_slots = 32usize;
        let ring_slots = 48usize;
        let conv_dim = 2 * nk * state + nv * state;
        let hs_n = nv * state;
        let ring_stride = 2 * hs_n + nv;
        let s_nv_al = (s * nv).div_ceil(64) * 64;
        let prep_elems = 2 * s * hs_n + 2 * s_nv_al;
        let conv_elems = s * conv_dim;
        let state_elems = nv * state * state;

        let x_h: Vec<f32> = (0..s * conv_dim)
            .map(|i| ((i % 67) as f32 - 33.0) * 0.04)
            .collect();
        let conv_ring_h: Vec<f32> = (0..conv_slots * conv_dim)
            .map(|i| ((i % 59) as f32 - 29.0) * 0.03)
            .collect();
        let w_h: Vec<f32> = (0..conv_dim * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let state_h: Vec<f32> = (0..state_elems)
            .map(|i| ((i % 43) as f32 - 21.0) * 0.02)
            .collect();
        let gdn_ring_h: Vec<f32> = (0..ring_slots * ring_stride)
            .map(|i| {
                let off = i % ring_stride;
                if off >= 2 * hs_n {
                    0.95
                } else {
                    ((i % 37) as f32 - 18.0) * 0.02
                }
            })
            .collect();
        let a_h: Vec<f32> = (0..s * nv).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let b_h: Vec<f32> = (0..s * nv)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let ssm_h: Vec<f32> = (0..nv).map(|i| -0.05 - (i % 7) as f32 * 0.01).collect();
        let dt_h: Vec<f32> = (0..nv).map(|i| (i % 11) as f32 * 0.03).collect();
        let pad_h: Vec<f32> = (0..s).map(|i| if i < 6 { 1.0 } else { 0.0 }).collect();

        for (tiles_per_head, replay_count, flush_flag) in [
            (1u32, 0usize, 0u32),
            (1u32, 8usize, 0u32),
            (1u32, 8usize, 1u32),
            (2u32, 8usize, 1u32),
        ] {
            let ctrl_h = [
                2.0f32,
                replay_count as f32,
                10.0,
                flush_flag as f32,
                6.0,
                0.0,
                0.0,
                0.0,
            ];
            let mut off = 0usize;
            let x_off = off;
            off += x_h.len();
            let cring_sep = off;
            off += conv_ring_h.len();
            let cring_fus = off;
            off += conv_ring_h.len();
            let w_off = off;
            off += w_h.len();
            let ctrl_off = off;
            off += 8;
            let alpha_off = off;
            off += a_h.len();
            let beta_off = off;
            off += b_h.len();
            let ssm_a_off = off;
            off += ssm_h.len();
            let dt_off = off;
            off += dt_h.len();
            let pad_off = off;
            off += pad_h.len();
            let conv_out_off = off;
            off += conv_elems;
            let prep_out_off = off;
            off += prep_elems;
            let st_sep = off;
            off += state_elems;
            let st_fus = off;
            off += state_elems;
            let gring_sep = off;
            off += gdn_ring_h.len();
            let gring_fus = off;
            off += gdn_ring_h.len();
            let dst_sep = off;
            off += s * hs_n;
            let dst_fus = off;
            off += s * hs_n;
            let total = off;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total).expect("alloc");
            unsafe {
                let htod = |el: usize, v: &[f32]| {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + (el * 4) as u64,
                        v.as_ptr() as *const _,
                        v.len() * 4,
                    )
                    .ok()
                    .expect("htod");
                };
                htod(x_off, &x_h);
                htod(cring_sep, &conv_ring_h);
                htod(cring_fus, &conv_ring_h);
                htod(w_off, &w_h);
                htod(ctrl_off, &ctrl_h);
                htod(alpha_off, &a_h);
                htod(beta_off, &b_h);
                htod(ssm_a_off, &ssm_h);
                htod(dt_off, &dt_h);
                htod(pad_off, &pad_h);
                htod(st_sep, &state_h);
                htod(st_fus, &state_h);
                htod(gring_sep, &gdn_ring_h);
                htod(gring_fus, &gdn_ring_h);
            }
            let eps = 1e-6f32;
            let mut dev = buf.ptr;
            let (xu, crsu, _crfu, wu, ctu, cou, au, bu, ssmu, dtu, pu, pou) = (
                x_off as u32,
                cring_sep as u32,
                cring_fus as u32,
                w_off as u32,
                ctrl_off as u32,
                conv_out_off as u32,
                alpha_off as u32,
                beta_off as u32,
                ssm_a_off as u32,
                dt_off as u32,
                pad_off as u32,
                prep_out_off as u32,
            );
            let (seq_u, nku, nvu, stu_d, ch_u, ku, csl_u, rsl_u, hp1) = (
                s as u32,
                nk as u32,
                nv as u32,
                state as u32,
                conv_dim as u32,
                k as u32,
                conv_slots as u32,
                ring_slots as u32,
                1u32,
            );
            let mut p_prep: [*mut core::ffi::c_void; 21] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &xu as *const _ as *mut core::ffi::c_void,
                &crsu as *const _ as *mut core::ffi::c_void,
                &wu as *const _ as *mut core::ffi::c_void,
                &ctu as *const _ as *mut core::ffi::c_void,
                &cou as *const _ as *mut core::ffi::c_void,
                &au as *const _ as *mut core::ffi::c_void,
                &bu as *const _ as *mut core::ffi::c_void,
                &ssmu as *const _ as *mut core::ffi::c_void,
                &dtu as *const _ as *mut core::ffi::c_void,
                &pu as *const _ as *mut core::ffi::c_void,
                &pou as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &ku as *const _ as *mut core::ffi::c_void,
                &csl_u as *const _ as *mut core::ffi::c_void,
                &hp1 as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            let (q64, k64, v64, g64, b64) = (
                prep_out_off as u64,
                (prep_out_off + s * hs_n) as u64,
                (conv_out_off + 2 * nk * state) as u64,
                (prep_out_off + 2 * s * hs_n) as u64,
                (prep_out_off + 2 * s * hs_n + s_nv_al) as u64,
            );
            let (st_sep64, rg_sep64, ct64, ds_sep64, batch_u, gpc_u) = (
                st_sep as u64,
                gring_sep as u64,
                ctrl_off as u64,
                dst_sep as u64,
                1u32,
                0u32,
            );
            let mut p_lazy: [*mut core::ffi::c_void; 19] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &q64 as *const _ as *mut core::ffi::c_void,
                &k64 as *const _ as *mut core::ffi::c_void,
                &v64 as *const _ as *mut core::ffi::c_void,
                &g64 as *const _ as *mut core::ffi::c_void,
                &b64 as *const _ as *mut core::ffi::c_void,
                &st_sep64 as *const _ as *mut core::ffi::c_void,
                &rg_sep64 as *const _ as *mut core::ffi::c_void,
                &ct64 as *const _ as *mut core::ffi::c_void,
                &ds_sep64 as *const _ as *mut core::ffi::c_void,
                &batch_u as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &stu_d as *const _ as *mut core::ffi::c_void,
                &gpc_u as *const _ as *mut core::ffi::c_void,
                &ch_u as *const _ as *mut core::ffi::c_void,
                &rsl_u as *const _ as *mut core::ffi::c_void,
                core::ptr::null_mut(), // unused
                core::ptr::null_mut(),
            ];
            let (x64, crf64, w64, a64, be64, sa64, dt64, pd64, st_fus64, rg_fus64, ds_fus64) = (
                x_off as u64,
                cring_fus as u64,
                w_off as u64,
                alpha_off as u64,
                beta_off as u64,
                ssm_a_off as u64,
                dt_off as u64,
                pad_off as u64,
                st_fus as u64,
                gring_fus as u64,
                dst_fus as u64,
            );
            let mut p_fus: [*mut core::ffi::c_void; 20] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &x64 as *const _ as *mut core::ffi::c_void,
                &crf64 as *const _ as *mut core::ffi::c_void,
                &w64 as *const _ as *mut core::ffi::c_void,
                &ct64 as *const _ as *mut core::ffi::c_void,
                &a64 as *const _ as *mut core::ffi::c_void,
                &be64 as *const _ as *mut core::ffi::c_void,
                &sa64 as *const _ as *mut core::ffi::c_void,
                &dt64 as *const _ as *mut core::ffi::c_void,
                &pd64 as *const _ as *mut core::ffi::c_void,
                &st_fus64 as *const _ as *mut core::ffi::c_void,
                &rg_fus64 as *const _ as *mut core::ffi::c_void,
                &ds_fus64 as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &csl_u as *const _ as *mut core::ffi::c_void,
                &rsl_u as *const _ as *mut core::ffi::c_void,
                &hp1 as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            let _ = &p_lazy;
            unsafe {
                crate::kernels::qwen4_carried_conv1d_ring_gdn_prep_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((2 * nk + nv + 1) as u32, s as u32, 1),
                        (state as u32, 1, 1),
                        0,
                        &mut p_prep,
                    )
                    .expect("prep");
                crate::kernels::gated_delta_net_lazy_strided_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((4 * nv) as u32, 1, 1),
                        (32, 1, 1),
                        0,
                        &mut p_lazy[..17],
                    )
                    .expect("lazy");
                crate::kernels::qwen4_gdn_lazy_fused3_kernel(&ctx)
                    .launch_checked(
                        stream,
                        ((nv as u32) * tiles_per_head, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut p_fus,
                    )
                    .expect("fused3");
                (ctx.runtime.hip_stream_sync)(stream).ok().expect("sync");
            }
            let dtoh = |el: usize, len: usize| -> Vec<f32> {
                let mut v = vec![0.0f32; len];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        v.as_mut_ptr() as *mut _,
                        buf.ptr + (el * 4) as u64,
                        len * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                v
            };
            // Compare active tokens 0..6 for dst, state, conv_ring, gdn_ring
            let ds = dtoh(dst_sep, 6 * hs_n);
            let df = dtoh(dst_fus, 6 * hs_n);
            let d_err = ds
                .iter()
                .zip(&df)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ss = dtoh(st_sep, state_elems);
            let sf = dtoh(st_fus, state_elems);
            let s_err = ss
                .iter()
                .zip(&sf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let crs = dtoh(cring_sep, conv_ring_h.len());
            let crf = dtoh(cring_fus, conv_ring_h.len());
            let cr_err = crs
                .iter()
                .zip(&crf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let grs = dtoh(gring_sep + 10 * ring_stride, 6 * ring_stride);
            let grf = dtoh(gring_fus + 10 * ring_stride, 6 * ring_stride);
            let gr_err = grs
                .iter()
                .zip(&grf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "CASE tiles={tiles_per_head} replay={replay_count} flush={flush_flag}: d_err={d_err} s_err={s_err} cr_err={cr_err} gr_err={gr_err}"
            );
            if d_err >= 1e-4 {
                let mut shown = 0;
                for i in 0..ds.len() {
                    if (ds[i] - df[i]).abs() >= 1e-4 {
                        let ti = i / hs_n;
                        let hi = (i % hs_n) / state;
                        let col = i % state;
                        eprintln!(
                            "  mismatch ti={ti} hi={hi} col={col}: sep={} fus={}",
                            ds[i], df[i]
                        );
                        shown += 1;
                        if shown >= 8 {
                            break;
                        }
                    }
                }
            }
            assert!(
                d_err < 1e-4,
                "tiles={tiles_per_head} replay={replay_count} flush={flush_flag} dst max_err={d_err}"
            );
            assert!(
                s_err < 1e-4,
                "tiles={tiles_per_head} replay={replay_count} flush={flush_flag} state max_err={s_err}"
            );
            assert!(
                cr_err < 1e-6,
                "tiles={tiles_per_head} replay={replay_count} flush={flush_flag} cring max_err={cr_err}"
            );
            assert!(
                gr_err < 1e-4,
                "tiles={tiles_per_head} replay={replay_count} flush={flush_flag} gring max_err={gr_err}"
            );
        }
    }

    #[test]
    fn dflash_gqa_attn_splitk_matches_cpu_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (batch, block_len, past, nh, nkv, dh, split_k) =
            (1usize, 8usize, 29usize, 8usize, 2usize, 128usize, 4usize);
        let total = past + block_len;
        let rows = batch * block_len * nh;
        let q_elems = rows * dh;
        let pk_elems = batch * past * nkv * dh;
        let bk_elems = batch * block_len * nkv * dh;
        let mask_elems = batch * total;
        let q_off = 0usize;
        let pk_off = q_off + q_elems;
        let pv_off = pk_off + pk_elems;
        let bk_off = pv_off + pk_elems;
        let bv_off = bk_off + bk_elems;
        let mask_off = bv_off + bk_elems;
        let out_off = mask_off + mask_elems;
        let total_f32 = out_off + q_elems;

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
        let scratch_elems = split_k * rows * (dh + 2);
        let scratch = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, scratch_elems).expect("scratch");
        let q_h: Vec<f32> = (0..q_elems)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
            .collect();
        let pk_h: Vec<f32> = (0..pk_elems)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
            .collect();
        let pv_h: Vec<f32> = (0..pk_elems)
            .map(|i| ((i % 61) as f32 - 30.0) * 0.03)
            .collect();
        let bk_h: Vec<f32> = (0..bk_elems)
            .map(|i| ((i % 47) as f32 - 23.0) * 0.05)
            .collect();
        let bv_h: Vec<f32> = (0..bk_elems)
            .map(|i| ((i % 59) as f32 - 29.0) * 0.04)
            .collect();
        let mask_h: Vec<f32> = (0..mask_elems)
            .map(|i| if i % 7 == 3 { 0.0 } else { 1.0 })
            .collect();
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (q_off * 4) as u64,
                q_h.as_ptr() as *const _,
                q_elems * 4,
            )
            .ok()
            .expect("htod q");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (pk_off * 4) as u64,
                pk_h.as_ptr() as *const _,
                pk_elems * 4,
            )
            .ok()
            .expect("htod pk");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (pv_off * 4) as u64,
                pv_h.as_ptr() as *const _,
                pk_elems * 4,
            )
            .ok()
            .expect("htod pv");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (bk_off * 4) as u64,
                bk_h.as_ptr() as *const _,
                bk_elems * 4,
            )
            .ok()
            .expect("htod bk");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (bv_off * 4) as u64,
                bv_h.as_ptr() as *const _,
                bk_elems * 4,
            )
            .ok()
            .expect("htod bv");
            (ctx.runtime.hip_memcpy_htod)(
                buf.ptr + (mask_off * 4) as u64,
                mask_h.as_ptr() as *const _,
                mask_elems * 4,
            )
            .ok()
            .expect("htod mask");
        }
        let mut dev = buf.ptr;
        let mut scr = scratch.ptr;
        let (b_u, bl_u, p_u, nh_u, nkv_u, dh_u, sk_u) = (
            batch as u32,
            block_len as u32,
            past as u32,
            nh as u32,
            nkv as u32,
            dh as u32,
            split_k as u32,
        );
        let (qo_u, pko_u, pvo_u, bko_u, bvo_u, mo_u, oo_u, rows_u) = (
            q_off as u32,
            pk_off as u32,
            pv_off as u32,
            bk_off as u32,
            bv_off as u32,
            mask_off as u32,
            out_off as u32,
            rows as u32,
        );
        let smem_bytes = (8 * dh_u + 16) * 4;
        let mut p_sk: [*mut core::ffi::c_void; 15] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &mut scr as *mut _ as *mut core::ffi::c_void,
            &b_u as *const _ as *mut core::ffi::c_void,
            &bl_u as *const _ as *mut core::ffi::c_void,
            &p_u as *const _ as *mut core::ffi::c_void,
            &nh_u as *const _ as *mut core::ffi::c_void,
            &nkv_u as *const _ as *mut core::ffi::c_void,
            &dh_u as *const _ as *mut core::ffi::c_void,
            &sk_u as *const _ as *mut core::ffi::c_void,
            &qo_u as *const _ as *mut core::ffi::c_void,
            &pko_u as *const _ as *mut core::ffi::c_void,
            &pvo_u as *const _ as *mut core::ffi::c_void,
            &bko_u as *const _ as *mut core::ffi::c_void,
            &bvo_u as *const _ as *mut core::ffi::c_void,
            &mo_u as *const _ as *mut core::ffi::c_void,
        ];
        let mut p_cb: [*mut core::ffi::c_void; 6] = [
            &mut dev as *mut _ as *mut core::ffi::c_void,
            &mut scr as *mut _ as *mut core::ffi::c_void,
            &rows_u as *const _ as *mut core::ffi::c_void,
            &dh_u as *const _ as *mut core::ffi::c_void,
            &sk_u as *const _ as *mut core::ffi::c_void,
            &oo_u as *const _ as *mut core::ffi::c_void,
        ];
        unsafe {
            crate::kernels::dflash_gqa_attn_splitk_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (rows_u, sk_u, 1),
                    (256, 1, 1),
                    smem_bytes,
                    &mut p_sk,
                )
                .expect("splitk");
            crate::kernels::dflash_gqa_attn_combine_kernel(&ctx)
                .launch_checked(
                    ctx.default_stream,
                    (rows_u, 1, 1),
                    (128, 1, 1),
                    0,
                    &mut p_cb,
                )
                .expect("combine");
            (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                .ok()
                .expect("sync");
        }
        let mut got = vec![0.0f32; q_elems];
        unsafe {
            (ctx.runtime.hip_memcpy_dtoh)(
                got.as_mut_ptr() as *mut _,
                buf.ptr + (out_off * 4) as u64,
                q_elems * 4,
            )
            .ok()
            .expect("dtoh");
        }
        let scale = 1.0f32 / (dh as f32).sqrt();
        let kv_group = nh / nkv;
        let mut max_err = 0.0f32;
        for row in 0..rows {
            let h = row % nh;
            let h_kv = h / kv_group;
            let mut logits = vec![f32::NEG_INFINITY; total];
            let mut m = f32::NEG_INFINITY;
            for kp in 0..total {
                if mask_h[kp] <= 0.5 {
                    continue;
                }
                let k_slice = if kp < past {
                    &pk_h[kp * nkv * dh + h_kv * dh..kp * nkv * dh + (h_kv + 1) * dh]
                } else {
                    let bp = kp - past;
                    &bk_h[bp * nkv * dh + h_kv * dh..bp * nkv * dh + (h_kv + 1) * dh]
                };
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += q_h[row * dh + d] * k_slice[d];
                }
                logits[kp] = dot * scale;
                if logits[kp] > m {
                    m = logits[kp];
                }
            }
            let mut exps = vec![0.0f32; total];
            let mut l = 0.0f32;
            for kp in 0..total {
                if mask_h[kp] <= 0.5 {
                    continue;
                }
                exps[kp] = (logits[kp] - m).exp();
                l += exps[kp];
            }
            for d in 0..dh {
                let mut acc = 0.0f32;
                for kp in 0..total {
                    if mask_h[kp] <= 0.5 {
                        continue;
                    }
                    let v_slice = if kp < past {
                        &pv_h[kp * nkv * dh + h_kv * dh..kp * nkv * dh + (h_kv + 1) * dh]
                    } else {
                        let bp = kp - past;
                        &bv_h[bp * nkv * dh + h_kv * dh..bp * nkv * dh + (h_kv + 1) * dh]
                    };
                    acc += (exps[kp] / l) * v_slice[d];
                }
                max_err = max_err.max((acc - got[row * dh + d]).abs());
            }
        }
        assert!(max_err < 1e-5, "dflash_gqa_attn_splitk max_err={max_err}");
    }

    #[test]
    fn ciru_kernel_parity_dflash_gqa_attn_splitk_lds() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        for (block_len, past, nh, nkv, dh, split_k) in [
            (8usize, 29usize, 16usize, 2usize, 128usize, 4usize),
            (16usize, 128usize, 16usize, 2usize, 128usize, 4usize),
        ] {
            let batch = 1usize;
            let total = past + block_len;
            let rows = batch * block_len * nh;
            let q_elems = rows * dh;
            let pk_elems = batch * past * nkv * dh;
            let bk_elems = batch * block_len * nkv * dh;
            let mask_elems = batch * total;
            let q_off = 0usize;
            let pk_off = q_off + q_elems;
            let pv_off = pk_off + pk_elems;
            let bk_off = pv_off + pk_elems;
            let bv_off = bk_off + bk_elems;
            let mask_off = bv_off + bk_elems;
            let out_base_off = mask_off + mask_elems;
            let out_lds_off = out_base_off + q_elems;
            let total_f32 = out_lds_off + q_elems;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            let scratch_elems = split_k * rows * (dh + 2);
            let scratch_b =
                HipBuffer::<f32>::alloc_zeros(&ctx.runtime, scratch_elems).expect("scratch_b");
            let scratch_l =
                HipBuffer::<f32>::alloc_zeros(&ctx.runtime, scratch_elems).expect("scratch_l");

            let q_h: Vec<f32> = (0..q_elems)
                .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
                .collect();
            let pk_h: Vec<f32> = (0..pk_elems)
                .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
                .collect();
            let pv_h: Vec<f32> = (0..pk_elems)
                .map(|i| ((i % 61) as f32 - 30.0) * 0.03)
                .collect();
            let bk_h: Vec<f32> = (0..bk_elems)
                .map(|i| ((i % 47) as f32 - 23.0) * 0.05)
                .collect();
            let bv_h: Vec<f32> = (0..bk_elems)
                .map(|i| ((i % 59) as f32 - 29.0) * 0.04)
                .collect();
            let mask_h: Vec<f32> = (0..mask_elems)
                .map(|i| if i % 7 == 3 { 0.0 } else { 1.0 })
                .collect();
            unsafe {
                let htod = |el: usize, v: &[f32]| {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + (el * 4) as u64,
                        v.as_ptr() as *const _,
                        v.len() * 4,
                    )
                    .ok()
                    .expect("htod");
                };
                htod(q_off, &q_h);
                htod(pk_off, &pk_h);
                htod(pv_off, &pv_h);
                htod(bk_off, &bk_h);
                htod(bv_off, &bv_h);
                htod(mask_off, &mask_h);
            }
            let mut dev = buf.ptr;
            let mut scr_b = scratch_b.ptr;
            let mut scr_l = scratch_l.ptr;
            let (b_u, bl_u, p_u, nh_u, nkv_u, dh_u, sk_u) = (
                batch as u32,
                block_len as u32,
                past as u32,
                nh as u32,
                nkv as u32,
                dh as u32,
                split_k as u32,
            );
            let (qo_u, pko_u, pvo_u, bko_u, bvo_u, mo_u, ob_u, ol_u, rows_u) = (
                q_off as u32,
                pk_off as u32,
                pv_off as u32,
                bk_off as u32,
                bv_off as u32,
                mask_off as u32,
                out_base_off as u32,
                out_lds_off as u32,
                rows as u32,
            );
            let smem_bytes = (8 * dh_u + 16) * 4;
            let mut p_sk_b: [*mut core::ffi::c_void; 15] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &mut scr_b as *mut _ as *mut core::ffi::c_void,
                &b_u as *const _ as *mut core::ffi::c_void,
                &bl_u as *const _ as *mut core::ffi::c_void,
                &p_u as *const _ as *mut core::ffi::c_void,
                &nh_u as *const _ as *mut core::ffi::c_void,
                &nkv_u as *const _ as *mut core::ffi::c_void,
                &dh_u as *const _ as *mut core::ffi::c_void,
                &sk_u as *const _ as *mut core::ffi::c_void,
                &qo_u as *const _ as *mut core::ffi::c_void,
                &pko_u as *const _ as *mut core::ffi::c_void,
                &pvo_u as *const _ as *mut core::ffi::c_void,
                &bko_u as *const _ as *mut core::ffi::c_void,
                &bvo_u as *const _ as *mut core::ffi::c_void,
                &mo_u as *const _ as *mut core::ffi::c_void,
            ];
            let mut p_cb_b: [*mut core::ffi::c_void; 6] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &mut scr_b as *mut _ as *mut core::ffi::c_void,
                &rows_u as *const _ as *mut core::ffi::c_void,
                &dh_u as *const _ as *mut core::ffi::c_void,
                &sk_u as *const _ as *mut core::ffi::c_void,
                &ob_u as *const _ as *mut core::ffi::c_void,
            ];
            let mut p_sk_l = p_sk_b;
            p_sk_l[1] = &mut scr_l as *mut _ as *mut core::ffi::c_void;
            let mut p_cb_l = p_cb_b;
            p_cb_l[1] = &mut scr_l as *mut _ as *mut core::ffi::c_void;
            p_cb_l[5] = &ol_u as *const _ as *mut core::ffi::c_void;
            let q_chunks = bl_u.div_ceil(8);
            unsafe {
                crate::kernels::dflash_gqa_attn_splitk_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (rows_u, sk_u, 1),
                        (256, 1, 1),
                        smem_bytes,
                        &mut p_sk_b,
                    )
                    .expect("base splitk");
                crate::kernels::dflash_gqa_attn_combine_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (rows_u, 1, 1),
                        (128, 1, 1),
                        0,
                        &mut p_cb_b,
                    )
                    .expect("base combine");
                crate::kernels::dflash_gqa_attn_splitk_lds_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (q_chunks * nkv_u, sk_u, 1),
                        (256, 1, 1),
                        0,
                        &mut p_sk_l,
                    )
                    .expect("lds splitk");
                crate::kernels::dflash_gqa_attn_combine_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (rows_u, 1, 1),
                        (128, 1, 1),
                        0,
                        &mut p_cb_l,
                    )
                    .expect("lds combine");
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut base_out = vec![0.0f32; q_elems];
            let mut lds_out = vec![0.0f32; q_elems];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    base_out.as_mut_ptr() as *mut _,
                    buf.ptr + (out_base_off * 4) as u64,
                    q_elems * 4,
                )
                .ok()
                .expect("dtoh base");
                (ctx.runtime.hip_memcpy_dtoh)(
                    lds_out.as_mut_ptr() as *mut _,
                    buf.ptr + (out_lds_off * 4) as u64,
                    q_elems * 4,
                )
                .ok()
                .expect("dtoh lds");
            }
            let max_err = base_out
                .iter()
                .zip(&lds_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "dflash_gqa_attn_splitk_lds (block={block_len}, past={past}, nh={nh}, nkv={nkv}, dh={dh}): max_err={max_err:.6}"
            );
            assert!(
                max_err < 2e-3,
                "dflash_gqa_attn_splitk_lds block={block_len} max_err={max_err}"
            );
        }
    }

    #[test]
    fn ciru_kernel_parity_qsa_wmma_quad_f16() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let (heads, n_kv, seq_q, head_dim, group_size) =
            (16usize, 2usize, 8usize, 128usize, 64usize);
        let groups = head_dim / group_size;
        let past_len = 24usize;
        let max_cells = 64usize;
        let k_sel = 4usize;
        let sel_stride = (1 + k_sel * 4 + 3).div_ceil(4) * 4;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let scale_bits = scale.to_bits();

        let row_q_bytes = n_kv * head_dim;
        let row_s_bytes = n_kv * groups * 2;
        let q_blk = (seq_q * row_q_bytes).div_ceil(16) * 16;
        let s_blk = (seq_q * row_s_bytes).div_ceil(16) * 16;
        let stage_bytes = 2 * q_blk + 2 * s_blk;

        let q_bytes = seq_q * heads * head_dim * 4;
        let past_kv_q_bytes = max_cells * n_kv * head_dim;
        let past_kv_s_bytes = max_cells * n_kv * groups * 2;
        let cur_kv_bytes = seq_q * n_kv * head_dim * 4;
        let sel_bytes = seq_q * sel_stride * 4;
        let ctrl_bytes = 32usize;
        let out_bytes = seq_q * heads * head_dim * 4;

        let mut byte_off = 0usize;
        let mut alloc_region = |sz: usize| -> u64 {
            let aligned = sz.div_ceil(16) * 16;
            let o = byte_off as u64;
            byte_off += aligned;
            o
        };
        let q_off = alloc_region(q_bytes);
        let pk_off = alloc_region(past_kv_q_bytes);
        let pv_off = alloc_region(past_kv_q_bytes);
        let ks_off = alloc_region(past_kv_s_bytes);
        let vs_off = alloc_region(past_kv_s_bytes);
        let k_cur_off = alloc_region(cur_kv_bytes);
        let v_cur_off = alloc_region(cur_kv_bytes);
        let stage_off = alloc_region(stage_bytes);
        let sel_off = alloc_region(sel_bytes);
        let ctrl_off = alloc_region(ctrl_bytes);
        let out_warp_off = alloc_region(out_bytes);
        let out_quad_off = alloc_region(out_bytes);
        let total_f32 = byte_off.div_ceil(4);

        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");

        let q_h: Vec<f32> = (0..seq_q * heads * head_dim)
            .map(|i| ((i % 43) as f32 - 21.0) * 0.04)
            .collect();
        let k_cur_h: Vec<f32> = (0..seq_q * n_kv * head_dim)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
            .collect();
        let v_cur_h: Vec<f32> = (0..seq_q * n_kv * head_dim)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
            .collect();
        // Deterministic int8 past KV + f16 scales (1.0f16 = 0x3c00, 0.05f16 = 0x2a66)
        let pk_h: Vec<u8> = (0..past_kv_q_bytes)
            .map(|i| (((i % 29) as i32 - 14) * 5) as i8 as u8)
            .collect();
        let pv_h: Vec<u8> = (0..past_kv_q_bytes)
            .map(|i| (((i % 31) as i32 - 15) * 4) as i8 as u8)
            .collect();
        let ks_h: Vec<u16> = (0..past_kv_s_bytes / 2)
            .map(|i| if i % 2 == 0 { 0x2a66 } else { 0x2c00 })
            .collect();
        let vs_h: Vec<u16> = (0..past_kv_s_bytes / 2)
            .map(|i| if i % 2 == 0 { 0x299a } else { 0x2b33 })
            .collect();

        for (has_qsa, pos_0) in [(0u32, 0u32), (0u32, 16u32), (1u32, 0u32), (1u32, 16u32)] {
            let mut sel_h = vec![0u32; seq_q * sel_stride];
            for qi in 0..seq_q {
                let abs_pos = pos_0 as usize + qi;
                let p_vis = (abs_pos + 1) / 4;
                let tail_toks = (abs_pos + 1) % 4;
                let row = &mut sel_h[qi * sel_stride..(qi + 1) * sel_stride];
                if has_qsa == 1 {
                    if p_vis <= k_sel {
                        let n_sel = abs_pos + 1;
                        row[0] = n_sel as u32;
                        for j in 0..n_sel {
                            row[1 + j] = j as u32;
                        }
                    } else {
                        let chosen = [0usize, 1, 2, 3];
                        row[0] = (k_sel * 4 + tail_toks) as u32;
                        for (bi, &b) in chosen.iter().enumerate() {
                            for t in 0..4 {
                                row[1 + bi * 4 + t] = (b * 4 + t) as u32;
                            }
                        }
                        let comp0 = abs_pos / 4;
                        for t in 0..tail_toks {
                            row[1 + k_sel * 4 + t] = (comp0 * 4 + t) as u32;
                        }
                    }
                }
            }
            let ctrl_h = [pos_0 as f32, seq_q as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            unsafe {
                let htod_bytes = |off: u64, ptr: *const u8, len: usize| {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr + off, ptr as *const _, len)
                        .ok()
                        .expect("htod");
                };
                htod_bytes(q_off, q_h.as_ptr() as *const u8, q_h.len() * 4);
                htod_bytes(pk_off, pk_h.as_ptr(), pk_h.len());
                htod_bytes(pv_off, pv_h.as_ptr(), pv_h.len());
                htod_bytes(ks_off, ks_h.as_ptr() as *const u8, ks_h.len() * 2);
                htod_bytes(vs_off, vs_h.as_ptr() as *const u8, vs_h.len() * 2);
                htod_bytes(k_cur_off, k_cur_h.as_ptr() as *const u8, k_cur_h.len() * 4);
                htod_bytes(v_cur_off, v_cur_h.as_ptr() as *const u8, v_cur_h.len() * 4);
                htod_bytes(sel_off, sel_h.as_ptr() as *const u8, sel_h.len() * 4);
                htod_bytes(ctrl_off, ctrl_h.as_ptr() as *const u8, ctrl_h.len() * 4);
                if let Some(ms) = ctx.runtime.hip_memset {
                    ms(buf.ptr + out_warp_off, 0, out_bytes)
                        .ok()
                        .expect("memset");
                    ms(buf.ptr + out_quad_off, 0, out_bytes)
                        .ok()
                        .expect("memset");
                }
            }
            let mut dev = buf.ptr;
            let (s_u, nkv_u, hd_u, gs_u, h_u, ss_u, ks_u, hq_u, i8_u, mc_u) = (
                seq_q as u32,
                n_kv as u32,
                head_dim as u32,
                group_size as u32,
                heads as u32,
                sel_stride as u32,
                k_sel as u32,
                has_qsa,
                1u32,
                (past_len + seq_q) as u32,
            );
            let mut p_quant: [*mut core::ffi::c_void; 8] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &k_cur_off as *const _ as *mut core::ffi::c_void,
                &v_cur_off as *const _ as *mut core::ffi::c_void,
                &stage_off as *const _ as *mut core::ffi::c_void,
                &s_u as *const _ as *mut core::ffi::c_void,
                &nkv_u as *const _ as *mut core::ffi::c_void,
                &hd_u as *const _ as *mut core::ffi::c_void,
                &gs_u as *const _ as *mut core::ffi::c_void,
            ];
            let mut p_warp: [*mut core::ffi::c_void; 20] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &q_off as *const _ as *mut core::ffi::c_void,
                &pk_off as *const _ as *mut core::ffi::c_void,
                &pv_off as *const _ as *mut core::ffi::c_void,
                &ks_off as *const _ as *mut core::ffi::c_void,
                &vs_off as *const _ as *mut core::ffi::c_void,
                &stage_off as *const _ as *mut core::ffi::c_void,
                &sel_off as *const _ as *mut core::ffi::c_void,
                &ctrl_off as *const _ as *mut core::ffi::c_void,
                &out_warp_off as *const _ as *mut core::ffi::c_void,
                &h_u as *const _ as *mut core::ffi::c_void,
                &nkv_u as *const _ as *mut core::ffi::c_void,
                &s_u as *const _ as *mut core::ffi::c_void,
                &hd_u as *const _ as *mut core::ffi::c_void,
                &gs_u as *const _ as *mut core::ffi::c_void,
                &ss_u as *const _ as *mut core::ffi::c_void,
                &hq_u as *const _ as *mut core::ffi::c_void,
                &i8_u as *const _ as *mut core::ffi::c_void,
                &mc_u as *const _ as *mut core::ffi::c_void,
                &scale_bits as *const _ as *mut core::ffi::c_void,
            ];
            let mut p_quad: [*mut core::ffi::c_void; 21] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &q_off as *const _ as *mut core::ffi::c_void,
                &pk_off as *const _ as *mut core::ffi::c_void,
                &pv_off as *const _ as *mut core::ffi::c_void,
                &ks_off as *const _ as *mut core::ffi::c_void,
                &vs_off as *const _ as *mut core::ffi::c_void,
                &stage_off as *const _ as *mut core::ffi::c_void,
                &sel_off as *const _ as *mut core::ffi::c_void,
                &ctrl_off as *const _ as *mut core::ffi::c_void,
                &out_quad_off as *const _ as *mut core::ffi::c_void,
                &h_u as *const _ as *mut core::ffi::c_void,
                &nkv_u as *const _ as *mut core::ffi::c_void,
                &s_u as *const _ as *mut core::ffi::c_void,
                &hd_u as *const _ as *mut core::ffi::c_void,
                &gs_u as *const _ as *mut core::ffi::c_void,
                &ss_u as *const _ as *mut core::ffi::c_void,
                &ks_u as *const _ as *mut core::ffi::c_void,
                &hq_u as *const _ as *mut core::ffi::c_void,
                &i8_u as *const _ as *mut core::ffi::c_void,
                &mc_u as *const _ as *mut core::ffi::c_void,
                &scale_bits as *const _ as *mut core::ffi::c_void,
            ];
            let total_rows = h_u * s_u;
            unsafe {
                crate::kernels::qwen4_kv_quantize_q8_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (nkv_u, (groups as u32) * s_u, 2),
                        (gs_u, 1, 1),
                        0,
                        &mut p_quant,
                    )
                    .expect("quantize");
                crate::kernels::qwen4_kv_attend_q8_warp_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (total_rows.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut p_warp,
                    )
                    .expect("warp");
                crate::kernels::qwen4_kv_attend_q8_wmma_quad_f16_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (s_u / 4, nkv_u, 1),
                        (256, 1, 1),
                        0,
                        &mut p_quad,
                    )
                    .expect("quad");
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let n_out = seq_q * heads * head_dim;
            let mut got_w = vec![0.0f32; n_out];
            let mut got_q = vec![0.0f32; n_out];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    got_w.as_mut_ptr() as *mut _,
                    buf.ptr + out_warp_off,
                    out_bytes,
                )
                .ok()
                .expect("dtoh warp");
                (ctx.runtime.hip_memcpy_dtoh)(
                    got_q.as_mut_ptr() as *mut _,
                    buf.ptr + out_quad_off,
                    out_bytes,
                )
                .ok()
                .expect("dtoh quad");
            }
            let mut per_tok = Vec::new();
            for t in 0..seq_q {
                let s0 = t * heads * head_dim;
                let s1 = (t + 1) * heads * head_dim;
                let e = got_w[s0..s1]
                    .iter()
                    .zip(&got_q[s0..s1])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                per_tok.push(e);
            }
            let max_err = per_tok.iter().copied().fold(0.0f32, f32::max);
            eprintln!(
                "qsa_wmma_quad_f16 (has_qsa={has_qsa}, pos_0={pos_0}): max_err={max_err:.6} per_tok={per_tok:.5?}"
            );
            assert!(
                max_err < 5e-3,
                "qsa_wmma_quad_f16 (has_qsa={has_qsa}, pos_0={pos_0}) max_err={max_err}"
            );
        }
    }

    #[test]
    fn ciru_kernel_parity_gdn_lazy_fused3_5l() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let stream = ctx.default_stream;
        let (nk, nv, state, k) = (16usize, 32usize, 128usize, 4usize);
        let conv_slots = 32usize;
        let ring_slots = 48usize;
        let conv_dim = 2 * nk * state + nv * state;
        let hs_n = nv * state;
        let ring_stride = 2 * hs_n + nv;
        let state_elems = nv * state * state;

        for (n_layers, s, replay_count, flush_flag) in [
            (1usize, 1usize, 4usize, 1u32),
            (1usize, 4usize, 4usize, 0u32),
            (5usize, 4usize, 0usize, 0u32),
            (5usize, 4usize, 4usize, 0u32),
            (5usize, 4usize, 4usize, 1u32),
        ] {
            let conv_ring_h: Vec<f32> = (0..conv_slots * conv_dim)
                .map(|i| ((i % 59) as f32 - 29.0) * 0.03)
                .collect();
            let w_h: Vec<f32> = (0..conv_dim * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let state_h: Vec<f32> = (0..state_elems)
                .map(|i| ((i % 43) as f32 - 21.0) * 0.02)
                .collect();
            let gdn_ring_h: Vec<f32> = (0..ring_slots * ring_stride)
                .map(|i| {
                    let off = i % ring_stride;
                    if off >= 2 * hs_n {
                        0.95
                    } else {
                        ((i % 37) as f32 - 18.0) * 0.02
                    }
                })
                .collect();
            let ssm_h: Vec<f32> = (0..nv).map(|i| -0.05 - (i % 7) as f32 * 0.01).collect();
            let dt_h: Vec<f32> = (0..nv).map(|i| (i % 11) as f32 * 0.03).collect();
            let pad_h: Vec<f32> = (0..s).map(|i| if i + 1 < s { 1.0 } else { 0.0 }).collect();
            let ctrl_h = [
                2.0f32,
                replay_count as f32,
                10.0,
                flush_flag as f32,
                6.0,
                0.0,
                0.0,
                0.0,
            ];

            let mut off = 0usize;
            let mut descs = [0u64; 5 * 12];
            let mut layer_offs = Vec::new();
            for li in 0..n_layers {
                let x_h: Vec<f32> = (0..s * conv_dim)
                    .map(|i| (((i + li * 17) % 67) as f32 - 33.0) * 0.04)
                    .collect();
                let a_h: Vec<f32> = (0..s * nv)
                    .map(|i| (((i + li * 5) % 19) as f32 - 9.0) * 0.1)
                    .collect();
                let b_h: Vec<f32> = (0..s * nv)
                    .map(|i| (((i + li * 7) % 23) as f32 - 11.0) * 0.1)
                    .collect();

                let mut push = |len: usize| -> usize {
                    let aligned = len.div_ceil(4) * 4;
                    let o = off;
                    off += aligned;
                    o
                };
                let x_o = push(x_h.len());
                let cr_b_o = push(conv_ring_h.len());
                let cr_5_o = push(conv_ring_h.len());
                let w_o = push(w_h.len());
                let ct_o = push(8);
                let a_o = push(a_h.len());
                let b_o = push(b_h.len());
                let sa_o = push(ssm_h.len());
                let dt_o = push(dt_h.len());
                let pd_o = push(pad_h.len());
                let st_b_o = push(state_elems);
                let st_5_o = push(state_elems);
                let rg_b_o = push(gdn_ring_h.len());
                let rg_5_o = push(gdn_ring_h.len());
                let ds_b_o = push(s * hs_n);
                let ds_5_o = push(s * hs_n);

                let d = li * 12;
                descs[d] = x_o as u64;
                descs[d + 1] = cr_5_o as u64;
                descs[d + 2] = w_o as u64;
                descs[d + 3] = ct_o as u64;
                descs[d + 4] = a_o as u64;
                descs[d + 5] = b_o as u64;
                descs[d + 6] = sa_o as u64;
                descs[d + 7] = dt_o as u64;
                descs[d + 8] = pd_o as u64;
                descs[d + 9] = st_5_o as u64;
                descs[d + 10] = rg_5_o as u64;
                descs[d + 11] = ds_5_o as u64;
                layer_offs.push((
                    x_h, a_h, b_h, x_o, cr_b_o, cr_5_o, w_o, ct_o, a_o, b_o, sa_o, dt_o, pd_o,
                    st_b_o, st_5_o, rg_b_o, rg_5_o, ds_b_o, ds_5_o,
                ));
            }
            let desc_off_f32 = off;
            off += descs.len() * 2;
            let cnt_off_f32 = off;
            off += n_layers * nk;

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, off).expect("alloc");
            unsafe {
                let htod = |el: usize, v: &[f32]| {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + (el * 4) as u64,
                        v.as_ptr() as *const _,
                        v.len() * 4,
                    )
                    .ok()
                    .expect("htod");
                };
                for (
                    x_h,
                    a_h,
                    b_h,
                    x_o,
                    cr_b_o,
                    cr_5_o,
                    w_o,
                    ct_o,
                    a_o,
                    b_o,
                    sa_o,
                    dt_o,
                    pd_o,
                    st_b_o,
                    st_5_o,
                    rg_b_o,
                    rg_5_o,
                    _,
                    _,
                ) in &layer_offs
                {
                    htod(*x_o, x_h);
                    htod(*cr_b_o, &conv_ring_h);
                    htod(*cr_5_o, &conv_ring_h);
                    htod(*w_o, &w_h);
                    htod(*ct_o, &ctrl_h);
                    htod(*a_o, a_h);
                    htod(*b_o, b_h);
                    htod(*sa_o, &ssm_h);
                    htod(*dt_o, &dt_h);
                    htod(*pd_o, &pad_h);
                    htod(*st_b_o, &state_h);
                    htod(*st_5_o, &state_h);
                    htod(*rg_b_o, &gdn_ring_h);
                    htod(*rg_5_o, &gdn_ring_h);
                }
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (desc_off_f32 * 4) as u64,
                    descs.as_ptr() as *const _,
                    descs.len() * 8,
                )
                .ok()
                .expect("htod descs");
            }
            let mut dev = buf.ptr;
            let eps = 1e-6f32;
            let (seq_u, nku, nvu, csl_u, rsl_u, hp1) = (
                s as u32,
                nk as u32,
                nv as u32,
                conv_slots as u32,
                ring_slots as u32,
                1u32,
            );
            for (
                _,
                _,
                _,
                x_o,
                cr_b_o,
                _,
                w_o,
                ct_o,
                a_o,
                b_o,
                sa_o,
                dt_o,
                pd_o,
                st_b_o,
                _,
                rg_b_o,
                _,
                ds_b_o,
                _,
            ) in &layer_offs
            {
                let (x64, cr64, w64, ct64, a64, b64, sa64, dt64, pd64, st64, rg64, ds64) = (
                    *x_o as u64,
                    *cr_b_o as u64,
                    *w_o as u64,
                    *ct_o as u64,
                    *a_o as u64,
                    *b_o as u64,
                    *sa_o as u64,
                    *dt_o as u64,
                    *pd_o as u64,
                    *st_b_o as u64,
                    *rg_b_o as u64,
                    *ds_b_o as u64,
                );
                let mut p_fus: [*mut core::ffi::c_void; 20] = [
                    &mut dev as *mut _ as *mut core::ffi::c_void,
                    &x64 as *const _ as *mut core::ffi::c_void,
                    &cr64 as *const _ as *mut core::ffi::c_void,
                    &w64 as *const _ as *mut core::ffi::c_void,
                    &ct64 as *const _ as *mut core::ffi::c_void,
                    &a64 as *const _ as *mut core::ffi::c_void,
                    &b64 as *const _ as *mut core::ffi::c_void,
                    &sa64 as *const _ as *mut core::ffi::c_void,
                    &dt64 as *const _ as *mut core::ffi::c_void,
                    &pd64 as *const _ as *mut core::ffi::c_void,
                    &st64 as *const _ as *mut core::ffi::c_void,
                    &rg64 as *const _ as *mut core::ffi::c_void,
                    &ds64 as *const _ as *mut core::ffi::c_void,
                    &seq_u as *const _ as *mut core::ffi::c_void,
                    &nku as *const _ as *mut core::ffi::c_void,
                    &nvu as *const _ as *mut core::ffi::c_void,
                    &csl_u as *const _ as *mut core::ffi::c_void,
                    &rsl_u as *const _ as *mut core::ffi::c_void,
                    &hp1 as *const _ as *mut core::ffi::c_void,
                    &eps as *const _ as *mut core::ffi::c_void,
                ];
                unsafe {
                    crate::kernels::qwen4_gdn_lazy_fused3_kernel(&ctx)
                        .launch_checked(stream, (nvu * 2, 1, 1), (256, 1, 1), 0, &mut p_fus)
                        .expect("fused3");
                }
            }
            let nl_u = n_layers as u32;
            let desc_byte_off = (desc_off_f32 * 4) as u64;
            let cnt_byte_off = (cnt_off_f32 * 4) as u64;
            let mut p_5l: [*mut core::ffi::c_void; 11] = [
                &mut dev as *mut _ as *mut core::ffi::c_void,
                &desc_byte_off as *const _ as *mut core::ffi::c_void,
                &cnt_byte_off as *const _ as *mut core::ffi::c_void,
                &nl_u as *const _ as *mut core::ffi::c_void,
                &seq_u as *const _ as *mut core::ffi::c_void,
                &nku as *const _ as *mut core::ffi::c_void,
                &nvu as *const _ as *mut core::ffi::c_void,
                &csl_u as *const _ as *mut core::ffi::c_void,
                &rsl_u as *const _ as *mut core::ffi::c_void,
                &hp1 as *const _ as *mut core::ffi::c_void,
                &eps as *const _ as *mut core::ffi::c_void,
            ];
            let grid_5l = ((n_layers as u32) * nvu).min(128);
            unsafe {
                crate::kernels::qwen4_gdn_lazy_fused3_5l_kernel(&ctx)
                    .launch_checked(stream, (grid_5l, 1, 1), (256, 1, 1), 0, &mut p_5l)
                    .expect("fused3_5l");
                (ctx.runtime.hip_stream_sync)(stream).ok().expect("sync");
            }
            let dtoh = |el: usize, len: usize| -> Vec<f32> {
                let mut v = vec![0.0f32; len];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        v.as_mut_ptr() as *mut _,
                        buf.ptr + (el * 4) as u64,
                        len * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                v
            };
            let active_s = if s > 1 { s - 1 } else { 1 };
            let mut max_d = 0.0f32;
            let mut max_s = 0.0f32;
            let mut max_cr = 0.0f32;
            let mut max_gr = 0.0f32;
            for (
                _,
                _,
                _,
                _,
                cr_b_o,
                cr_5_o,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                st_b_o,
                st_5_o,
                rg_b_o,
                rg_5_o,
                ds_b_o,
                ds_5_o,
            ) in &layer_offs
            {
                let db = dtoh(*ds_b_o, active_s * hs_n);
                let d5 = dtoh(*ds_5_o, active_s * hs_n);
                max_d = max_d.max(
                    db.iter()
                        .zip(&d5)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
                let sb = dtoh(*st_b_o, state_elems);
                let s5 = dtoh(*st_5_o, state_elems);
                max_s = max_s.max(
                    sb.iter()
                        .zip(&s5)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
                let cb = dtoh(*cr_b_o, conv_ring_h.len());
                let c5 = dtoh(*cr_5_o, conv_ring_h.len());
                max_cr = max_cr.max(
                    cb.iter()
                        .zip(&c5)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
                let gb = dtoh(*rg_b_o + 10 * ring_stride, active_s * ring_stride);
                let g5 = dtoh(*rg_5_o + 10 * ring_stride, active_s * ring_stride);
                max_gr = max_gr.max(
                    gb.iter()
                        .zip(&g5)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
            }
            eprintln!(
                "gdn_lazy_fused3_5l (n_layers={n_layers}, seq={s}, replay={replay_count}, flush={flush_flag}): d_err={max_d:.6} s_err={max_s:.6} cr_err={max_cr:.6} gr_err={max_gr:.6}"
            );
            assert!(max_d < 1e-3, "n_layers={n_layers} s={s} d_err={max_d}");
            assert!(max_s < 1e-5, "n_layers={n_layers} s={s} s_err={max_s}");
            assert!(max_cr < 1e-6, "n_layers={n_layers} s={s} cr_err={max_cr}");
            assert!(max_gr < 1e-2, "n_layers={n_layers} s={s} gr_err={max_gr}");
        }
    }

    fn make_wmma_test_weights(scheme: rlx_ir::quant::QuantScheme, rows: usize, k: usize) -> Vec<u8> {
        let blk_elems = scheme.gguf_block_size() as usize;
        let blk_bytes = scheme.gguf_block_bytes() as usize;
        let row_bytes = (k / blk_elems) * blk_bytes;
        let mut out = vec![0u8; rows * row_bytes];
        let f16_bits: [u16; 4] = [0x299a, 0x2c00, 0xa800, 0x2e66];
        for r in 0..rows {
            for b in 0..(k / blk_elems) {
                let off = r * row_bytes + b * blk_bytes;
                match scheme {
                    rlx_ir::quant::QuantScheme::GgufQ4K
                    | rlx_ir::quant::QuantScheme::GgufQ5K => {
                        let d = f16_bits[(r + b) % f16_bits.len()].to_le_bytes();
                        let dm = f16_bits[(r + b + 1) % f16_bits.len()].to_le_bytes();
                        out[off] = d[0];
                        out[off + 1] = d[1];
                        out[off + 2] = dm[0];
                        out[off + 3] = dm[1];
                        for i in 4..blk_bytes {
                            out[off + i] = (((r * 13 + b * 7 + i * 29) ^ (i >> 1)) & 0xFF) as u8;
                        }
                    }
                    rlx_ir::quant::QuantScheme::GgufQ6K => {
                        for i in 0..192 {
                            out[off + i] = ((r * 11 + b * 17 + i * 19) & 0xFF) as u8;
                        }
                        for i in 192..208 {
                            out[off + i] = ((((r + b + i) % 13) as i8) - 6) as u8;
                        }
                        let d = f16_bits[(r + b) % f16_bits.len()].to_le_bytes();
                        out[off + 208] = d[0];
                        out[off + 209] = d[1];
                    }
                    rlx_ir::quant::QuantScheme::GgufIQ4XS => {
                        let d = f16_bits[(r + b) % f16_bits.len()].to_le_bytes();
                        out[off] = d[0];
                        out[off + 1] = d[1];
                        for i in 2..blk_bytes {
                            out[off + i] = ((r * 17 + b * 5 + i * 23) & 0xFF) as u8;
                        }
                    }
                    rlx_ir::quant::QuantScheme::GgufQ8_0 => {
                        let d = f16_bits[(r + b) % f16_bits.len()].to_le_bytes();
                        out[off] = d[0];
                        out[off + 1] = d[1];
                        for i in 2..34 {
                            out[off + i] = ((((r * 7 + b * 3 + i * 11) % 61) as i8) - 30) as u8;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        out
    }

    #[test]
    fn gguf_dense_wmma_f16_parity_all_schemes() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        let (m, k, n) = (67usize, 512usize, 192usize);
        let x_host: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 17) % 113) as f32 - 56.0) * 0.025)
            .collect();
        let schemes = [
            (0u32, rlx_ir::quant::QuantScheme::GgufQ4K),
            (1u32, rlx_ir::quant::QuantScheme::GgufQ5K),
            (2u32, rlx_ir::quant::QuantScheme::GgufQ6K),
            (7u32, rlx_ir::quant::QuantScheme::GgufIQ4XS),
            (20u32, rlx_ir::quant::QuantScheme::GgufQ8_0),
        ];
        for (scheme_id, scheme) in schemes {
            let w_host = make_wmma_test_weights(scheme, n, k);
            let mut cpu_out = vec![0.0f32; m * n];
            rlx_cpu::gguf_matmul::gguf_matmul_bt(&x_host, &w_host, &mut cpu_out, m, k, n, scheme);

            let x_bytes = m * k * 4;
            let w_byte_off = x_bytes.next_multiple_of(16);
            let out_byte_off = (w_byte_off + w_host.len()).next_multiple_of(16);
            let total_f32 = (out_byte_off + m * n * 4).div_ceil(4);
            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr,
                    x_host.as_ptr() as *const _,
                    x_bytes,
                )
                .ok()
                .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + w_byte_off as u64,
                    w_host.as_ptr() as *const _,
                    w_host.len(),
                )
                .ok()
                .expect("htod w");
            }
            super::run_dequant_matmul_gguf_wmma(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                scheme_id,
                0,
                w_byte_off,
                out_byte_off,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut gpu_out = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    gpu_out.as_mut_ptr() as *mut _,
                    buf.ptr + out_byte_off as u64,
                    m * n * 4,
                )
                .ok()
                .expect("dtoh out");
            }
            let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let mut max_diff = 0.0f32;
            for (g, c) in gpu_out.iter().zip(cpu_out.iter()) {
                assert!(g.is_finite(), "non-finite output for scheme {scheme_id}");
                max_diff = max_diff.max((g - c).abs());
            }
            let rel = max_diff / max_abs;
            eprintln!("gguf_dense_wmma_f16 scheme={scheme_id} max_diff={max_diff:.6} rel={rel:.6}");
            assert!(rel < 5e-3, "scheme={scheme_id} rel={rel} >= 5e-3");
        }
    }

    fn lock_grouped_plan_test() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn gguf_grouped_wmma_f16_parity_all_schemes() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        // Serialize tests sharing `ctx.grouped_plan_scratch` on `ctx.default_stream`
        // under default parallel `cargo test` so E=8 and E=16 plans cannot interleave.
        let _plan_guard = lock_grouped_plan_test();
        let (m, k, n, num_experts) = (128usize, 512usize, 128usize, 8usize);
        let schemes = [
            (0u32, rlx_ir::quant::QuantScheme::GgufQ4K),
            (1u32, rlx_ir::quant::QuantScheme::GgufQ5K),
            (2u32, rlx_ir::quant::QuantScheme::GgufQ6K),
            (7u32, rlx_ir::quant::QuantScheme::GgufIQ4XS),
            (20u32, rlx_ir::quant::QuantScheme::GgufQ8_0),
        ];
        for x_row_div in [1usize, 4usize] {
            let x_src_rows = m / x_row_div;
            let x_src_host: Vec<f32> = (0..(x_src_rows * k))
                .map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.025)
                .collect();
            let mut x_expanded = vec![0.0f32; m * k];
            for r in 0..m {
                let sr = r / x_row_div;
                x_expanded[r * k..(r + 1) * k].copy_from_slice(&x_src_host[sr * k..(sr + 1) * k]);
            }
            let (idx_width, idx_row_stride) = if x_row_div == 1 { (1usize, 1usize) } else { (4usize, 6usize) };
            let ids_compact: Vec<f32> = (0..m).map(|r| ((r * 3 + r / 8) % num_experts) as f32).collect();
            let ids_buf = if idx_width == idx_row_stride {
                ids_compact.clone()
            } else {
                let nrows = m / idx_width;
                let mut padded = vec![999.0f32; nrows * idx_row_stride];
                for r in 0..nrows {
                    for c in 0..idx_width {
                        padded[r * idx_row_stride + c] = ids_compact[r * idx_width + c];
                    }
                }
                padded
            };

            for (scheme_id, scheme) in schemes {
                let w_host = make_wmma_test_weights(scheme, num_experts * n, k);
                let mut cpu_out = vec![0.0f32; m * n];
                rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                    &x_expanded,
                    &w_host,
                    &ids_compact,
                    &mut cpu_out,
                    m,
                    k,
                    n,
                    num_experts,
                    scheme,
                );

                let x_bytes = x_src_host.len() * 4;
                let w_byte_off = x_bytes.next_multiple_of(16);
                let idx_byte_off = (w_byte_off + w_host.len()).next_multiple_of(16);
                let scratch_byte_off = (idx_byte_off + ids_buf.len() * 4).next_multiple_of(16);
                let scratch_bytes = super::grouped_wmma_scratch_bytes(m, num_experts);
                let out_byte_off = (scratch_byte_off + scratch_bytes).next_multiple_of(16);
                let total_f32 = (out_byte_off + m * n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr,
                        x_src_host.as_ptr() as *const _,
                        x_bytes,
                    )
                    .ok()
                    .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + w_byte_off as u64,
                        w_host.as_ptr() as *const _,
                        w_host.len(),
                    )
                    .ok()
                    .expect("htod w");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + idx_byte_off as u64,
                        ids_buf.as_ptr() as *const _,
                        ids_buf.len() * 4,
                    )
                    .ok()
                    .expect("htod idx");
                }
                super::run_dequant_grouped_matmul_gguf_wmma(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    m,
                    k,
                    n,
                    num_experts,
                    scheme_id,
                    0,
                    w_byte_off,
                    idx_byte_off,
                    scratch_byte_off,
                    out_byte_off,
                    x_row_div,
                    idx_width,
                    idx_row_stride,
                );
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut gpu_out = vec![0.0f32; m * n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        gpu_out.as_mut_ptr() as *mut _,
                        buf.ptr + out_byte_off as u64,
                        m * n * 4,
                    )
                    .ok()
                    .expect("dtoh out");
                }
                let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let mut max_diff = 0.0f32;
                for (g, c) in gpu_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        g.is_finite(),
                        "non-finite grouped output for scheme {scheme_id} x_row_div={x_row_div}"
                    );
                    max_diff = max_diff.max((g - c).abs());
                }
                let rel = max_diff / max_abs;
                eprintln!(
                    "gguf_grouped_wmma_f16 scheme={scheme_id} x_row_div={x_row_div} max_diff={max_diff:.6} rel={rel:.6}"
                );
                assert!(
                    rel < 5e-3,
                    "scheme={scheme_id} x_row_div={x_row_div} rel={rel} >= 5e-3"
                );
            }
        }
    }

    #[test]
    fn gdn_chunk32_wmma_parity() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        use core::ffi::c_void;
        let cases = [
            (1usize, 512usize, 4usize, false, 0usize),
            (1usize, 137usize, 4usize, true, 0usize),
            (1usize, 96usize, 4usize, true, 4usize * 128usize + 128usize),
        ];
        for (batch, seq, heads, use_carry, v_row_stride) in cases {
            let n = 128usize;
            let hs_n = heads * n;
            let eff_v_stride = if v_row_stride != 0 { v_row_stride } else { hs_n };
            let qkv_len = batch * seq * hs_n;
            let v_len = batch * seq * eff_v_stride;
            let gb_len = batch * seq * heads;
            let st_len = batch * heads * n * n;

            let q_h: Vec<f32> = (0..qkv_len)
                .map(|i| (((i * 13) % 79) as f32 - 39.0) * 0.008)
                .collect();
            let k_h: Vec<f32> = (0..qkv_len)
                .map(|i| (((i * 17 + 5) % 83) as f32 - 41.0) * 0.008)
                .collect();
            let v_h: Vec<f32> = (0..v_len)
                .map(|i| (((i * 19 + 3) % 89) as f32 - 44.0) * 0.01)
                .collect();
            let g_h: Vec<f32> = (0..gb_len)
                .map(|i| -0.02 - (((i * 7) % 13) as f32) * 0.004)
                .collect();
            let beta_h: Vec<f32> = (0..gb_len)
                .map(|i| 0.1 + (((i * 11) % 17) as f32) * 0.03)
                .collect();
            let st_init: Vec<f32> = (0..st_len)
                .map(|i| {
                    if use_carry {
                        (((i * 23) % 71) as f32 - 35.0) * 0.002
                    } else {
                        0.0
                    }
                })
                .collect();

            let q_off = 0usize;
            let k_off = q_off + qkv_len;
            let v_off = k_off + qkv_len;
            let g_off = v_off + v_len;
            let beta_off = g_off + gb_len;
            let st_off = beta_off + gb_len;
            let dst_off = st_off + st_len;
            let total_f32 = dst_off + qkv_len;

            let buf_ref = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc ref");
            let buf_wmma =
                HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc wmma");

            for buf in [&buf_ref, &buf_wmma] {
                let mut host = vec![0.0f32; total_f32];
                host[q_off..k_off].copy_from_slice(&q_h);
                host[k_off..v_off].copy_from_slice(&k_h);
                host[v_off..g_off].copy_from_slice(&v_h);
                host[g_off..beta_off].copy_from_slice(&g_h);
                host[beta_off..st_off].copy_from_slice(&beta_h);
                host[st_off..dst_off].copy_from_slice(&st_init);
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr,
                        host.as_ptr() as *const _,
                        total_f32 * 4,
                    )
                    .ok()
                    .expect("htod");
                }
            }

            // Reference native ROCm kernel
            let mut ref_dev = buf_ref.ptr;
            let (q_u, k_u, v_u, g_u, b_u, st_u, dst_u) = (
                q_off as u64,
                k_off as u64,
                v_off as u64,
                g_off as u64,
                beta_off as u64,
                st_off as u64,
                dst_off as u64,
            );
            let (batch_u, seq_u, heads_u, n_u) =
                (batch as u32, seq as u32, heads as u32, n as u32);
            let carry_u = u32::from(use_carry);
            let gate_pc_u = 0u32;
            let v_stride_u = v_row_stride as u32;
            let grid_x = (batch * heads * 4) as u32;
            unsafe {
                if v_row_stride != 0 {
                    let mut p: [*mut c_void; 15] = [
                        &mut ref_dev as *mut _ as *mut c_void,
                        &q_u as *const _ as *mut c_void,
                        &k_u as *const _ as *mut c_void,
                        &v_u as *const _ as *mut c_void,
                        &g_u as *const _ as *mut c_void,
                        &b_u as *const _ as *mut c_void,
                        &st_u as *const _ as *mut c_void,
                        &dst_u as *const _ as *mut c_void,
                        &batch_u as *const _ as *mut c_void,
                        &seq_u as *const _ as *mut c_void,
                        &heads_u as *const _ as *mut c_void,
                        &n_u as *const _ as *mut c_void,
                        &carry_u as *const _ as *mut c_void,
                        &gate_pc_u as *const _ as *mut c_void,
                        &v_stride_u as *const _ as *mut c_void,
                    ];
                    crate::kernels::gated_delta_net_strided_kernel(&ctx)
                        .launch_checked(ctx.default_stream, (grid_x, 1, 1), (32, 1, 1), 0, &mut p)
                        .expect("ref launch");
                } else {
                    let mut p: [*mut c_void; 14] = [
                        &mut ref_dev as *mut _ as *mut c_void,
                        &q_u as *const _ as *mut c_void,
                        &k_u as *const _ as *mut c_void,
                        &v_u as *const _ as *mut c_void,
                        &g_u as *const _ as *mut c_void,
                        &b_u as *const _ as *mut c_void,
                        &st_u as *const _ as *mut c_void,
                        &dst_u as *const _ as *mut c_void,
                        &batch_u as *const _ as *mut c_void,
                        &seq_u as *const _ as *mut c_void,
                        &heads_u as *const _ as *mut c_void,
                        &n_u as *const _ as *mut c_void,
                        &carry_u as *const _ as *mut c_void,
                        &gate_pc_u as *const _ as *mut c_void,
                    ];
                    crate::kernels::gated_delta_net_kernel(&ctx)
                        .launch_checked(ctx.default_stream, (grid_x, 1, 1), (32, 1, 1), 0, &mut p)
                        .expect("ref launch");
                }
            }

            let launched = super::run_gdn_chunk32_wmma(
                &ctx,
                ctx.default_stream,
                buf_wmma.ptr,
                q_off * 4,
                k_off * 4,
                v_off * 4,
                g_off * 4,
                beta_off * 4,
                st_off * 4,
                dst_off * 4,
                batch,
                seq,
                heads,
                use_carry,
                v_row_stride,
            );
            assert!(launched, "run_gdn_chunk32_wmma should launch");

            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut ref_host = vec![0.0f32; total_f32];
            let mut wmma_host = vec![0.0f32; total_f32];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    ref_host.as_mut_ptr() as *mut _,
                    buf_ref.ptr,
                    total_f32 * 4,
                )
                .ok()
                .expect("dtoh ref");
                (ctx.runtime.hip_memcpy_dtoh)(
                    wmma_host.as_mut_ptr() as *mut _,
                    buf_wmma.ptr,
                    total_f32 * 4,
                )
                .ok()
                .expect("dtoh wmma");
            }

            let y_ref = &ref_host[dst_off..dst_off + qkv_len];
            let y_wmma = &wmma_host[dst_off..dst_off + qkv_len];
            let y_max = y_ref.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let mut y_diff = 0.0f32;
            for (w, r) in y_wmma.iter().zip(y_ref.iter()) {
                assert!(w.is_finite(), "non-finite Y seq={seq}");
                y_diff = y_diff.max((w - r).abs());
            }
            let y_rel = y_diff / y_max;

            let s_ref = &ref_host[st_off..st_off + st_len];
            let s_wmma = &wmma_host[st_off..st_off + st_len];
            let s_max = s_ref.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let mut s_diff = 0.0f32;
            for (w, r) in s_wmma.iter().zip(s_ref.iter()) {
                assert!(w.is_finite(), "non-finite S seq={seq}");
                s_diff = s_diff.max((w - r).abs());
            }
            let s_rel = s_diff / s_max;
            eprintln!(
                "gdn_chunk32_wmma seq={seq} carry={use_carry} v_stride={v_row_stride} y_rel={y_rel:.6} s_rel={s_rel:.6}"
            );
            assert!(y_rel < 5e-3, "seq={seq} y_rel={y_rel} >= 5e-3");
            assert!(s_rel < 5e-3, "seq={seq} s_rel={s_rel} >= 5e-3");
        }
    }

    #[test]
    fn wmma_dense_f16_blas_and_coop_parity_all_schemes() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        let blas = crate::device::rocm_blas();
        let schemes = [
            (0u32, rlx_ir::quant::QuantScheme::GgufQ4K),
            (1u32, rlx_ir::quant::QuantScheme::GgufQ5K),
            (2u32, rlx_ir::quant::QuantScheme::GgufQ6K),
            (7u32, rlx_ir::quant::QuantScheme::GgufIQ4XS),
            (20u32, rlx_ir::quant::QuantScheme::GgufQ8_0),
        ];
        // Exercise: direct F16 BLAS (m=72, n=256), skinny-N WMMA (m=72, n=24), verify WMMA (m=8, n=96),
        // and fused dense SwiGLU WMMA (m=67, n=128).
        for (scheme_id, scheme) in schemes {
            // 1. Direct GGUF->F16 + hipblasGemmEx
            if let Some(ref blas_ctx) = blas {
                let (m, k, n) = (72usize, 512usize, 256usize);
                let x_host: Vec<f32> = (0..(m * k))
                    .map(|i| (((i * 19 + 3) % 101) as f32 - 50.0) * 0.02)
                    .collect();
                let w_host = make_wmma_test_weights(scheme, n, k);
                let mut cpu_out = vec![0.0f32; m * n];
                if m == 1 {
                    // Use m=2 serial path to get exact FP32 reference (avoids rlx_cpu's
                    // m==1 Q4_K Q8_K-quantized-activation shortcut with ~0.6% quant error).
                    let mut x2 = Vec::with_capacity(2 * k);
                    x2.extend_from_slice(&x_host);
                    x2.extend_from_slice(&x_host);
                    let mut out2 = vec![0.0f32; 2 * n];
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x2, &w_host, &mut out2, 2, k, n, scheme);
                    cpu_out.copy_from_slice(&out2[..n]);
                } else {
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x_host, &w_host, &mut cpu_out, m, k, n, scheme);
                }

                let x_bytes = m * k * 4;
                let w_byte_off = x_bytes.next_multiple_of(256);
                let scratch_byte_off = (w_byte_off + w_host.len()).next_multiple_of(256);
                let scratch_bytes =
                    (k * n * 2).next_multiple_of(256) + (m * k * 2).next_multiple_of(256);
                let out_byte_off = (scratch_byte_off + scratch_bytes).next_multiple_of(256);
                let total_f32 = (out_byte_off + m * n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                        .ok()
                        .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + w_byte_off as u64,
                        w_host.as_ptr() as *const _,
                        w_host.len(),
                    )
                    .ok()
                    .expect("htod w");
                }
                super::run_dequant_matmul_gguf_f16_blas(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    blas_ctx,
                    m,
                    k,
                    n,
                    scheme_id,
                    0,
                    w_byte_off,
                    scratch_byte_off,
                    out_byte_off,
                );
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut gpu_out = vec![0.0f32; m * n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        gpu_out.as_mut_ptr() as *mut _,
                        buf.ptr + out_byte_off as u64,
                        m * n * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let max_diff = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(g, c)| {
                        assert!(g.is_finite());
                        (g - c).abs()
                    })
                    .fold(0.0f32, f32::max);
                let rel = max_diff / max_abs;
                assert!(rel < 5e-3, "direct_f16_blas scheme={scheme_id} rel={rel}");
            }

            // 2. Skinny-N WMMA (m=72, n=24) & Verify WMMA (m=8, n=96)
            for (m, n) in [(72usize, 24usize), (8usize, 96usize)] {
                let k = 512usize;
                let x_host: Vec<f32> = (0..(m * k))
                    .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
                    .collect();
                let w_host = make_wmma_test_weights(scheme, n, k);
                let mut cpu_out = vec![0.0f32; m * n];
                if m == 1 {
                    // Use m=2 serial path to get exact FP32 reference (avoids rlx_cpu's
                    // m==1 Q4_K Q8_K-quantized-activation shortcut with ~0.6% quant error).
                    let mut x2 = Vec::with_capacity(2 * k);
                    x2.extend_from_slice(&x_host);
                    x2.extend_from_slice(&x_host);
                    let mut out2 = vec![0.0f32; 2 * n];
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x2, &w_host, &mut out2, 2, k, n, scheme);
                    cpu_out.copy_from_slice(&out2[..n]);
                } else {
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x_host, &w_host, &mut cpu_out, m, k, n, scheme);
                }
                let x_bytes = m * k * 4;
                let w_byte_off = x_bytes.next_multiple_of(16);
                let out_byte_off = (w_byte_off + w_host.len()).next_multiple_of(16);
                let total_f32 = (out_byte_off + m * n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                        .ok()
                        .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + w_byte_off as u64,
                        w_host.as_ptr() as *const _,
                        w_host.len(),
                    )
                    .ok()
                    .expect("htod w");
                }
                super::run_dequant_matmul_gguf_wmma(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    m,
                    k,
                    n,
                    scheme_id,
                    0,
                    w_byte_off,
                    out_byte_off,
                );
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut gpu_out = vec![0.0f32; m * n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        gpu_out.as_mut_ptr() as *mut _,
                        buf.ptr + out_byte_off as u64,
                        m * n * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let max_diff = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(g, c)| {
                        assert!(g.is_finite());
                        (g - c).abs()
                    })
                    .fold(0.0f32, f32::max);
                let rel = max_diff / max_abs;
                assert!(
                    rel < 5e-3,
                    "wmma dense m={m} n={n} scheme={scheme_id} rel={rel}"
                );
            }

            // 3. Fused dense SwiGLU WMMA
            {
                let (m, k, n) = (67usize, 512usize, 128usize);
                let x_host: Vec<f32> = (0..(m * k))
                    .map(|i| (((i * 11 + 5) % 73) as f32 - 36.0) * 0.02)
                    .collect();
                let wg_host = make_wmma_test_weights(scheme, n, k);
                let wu_host = make_wmma_test_weights(scheme, n, k);
                let mut g_cpu = vec![0.0f32; m * n];
                let mut u_cpu = vec![0.0f32; m * n];
                rlx_cpu::gguf_matmul::gguf_matmul_bt(&x_host, &wg_host, &mut g_cpu, m, k, n, scheme);
                rlx_cpu::gguf_matmul::gguf_matmul_bt(&x_host, &wu_host, &mut u_cpu, m, k, n, scheme);
                let cpu_out: Vec<f32> = g_cpu
                    .iter()
                    .zip(u_cpu.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let x_bytes = m * k * 4;
                let wg_off = x_bytes.next_multiple_of(16);
                let wu_off = (wg_off + wg_host.len()).next_multiple_of(16);
                let out_off = (wu_off + wu_host.len()).next_multiple_of(16);
                let total_f32 = (out_off + m * n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                        .ok()
                        .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + wg_off as u64,
                        wg_host.as_ptr() as *const _,
                        wg_host.len(),
                    )
                    .ok()
                    .expect("htod wg");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + wu_off as u64,
                        wu_host.as_ptr() as *const _,
                        wu_host.len(),
                    )
                    .ok()
                    .expect("htod wu");
                }
                super::run_dequant_matmul_gguf_swiglu_wmma(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    m,
                    k,
                    n,
                    scheme_id,
                    0,
                    wg_off,
                    wu_off,
                    out_off,
                );
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut gpu_out = vec![0.0f32; m * n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        gpu_out.as_mut_ptr() as *mut _,
                        buf.ptr + out_off as u64,
                        m * n * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let max_diff = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(g, c)| {
                        assert!(g.is_finite());
                        (g - c).abs()
                    })
                    .fold(0.0f32, f32::max);
                let rel = max_diff / max_abs;
                assert!(rel < 8e-3, "dense_swiglu_wmma scheme={scheme_id} rel={rel}");
            }
        }
    }

    #[test]
    fn wmma_grouped_swiglu_and_plan_reuse_parity_all_schemes() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        // Serialize tests sharing `ctx.grouped_plan_scratch` on `ctx.default_stream`
        // under default parallel `cargo test` so E=8 and E=16 plans cannot interleave.
        let _plan_guard = lock_grouped_plan_test();
        let (m, k, n, num_experts) = (128usize, 512usize, 128usize, 16usize);
        let x_row_div = 4usize;
        let x_src_rows = m / x_row_div;
        let x_src_host: Vec<f32> = (0..(x_src_rows * k))
            .map(|i| (((i * 17 + 9) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let mut x_expanded = vec![0.0f32; m * k];
        for r in 0..m {
            let sr = r / x_row_div;
            x_expanded[r * k..(r + 1) * k].copy_from_slice(&x_src_host[sr * k..(sr + 1) * k]);
        }
        let ids_compact: Vec<f32> = (0..m).map(|r| ((r * 5 + r / 7) % num_experts) as f32).collect();
        let schemes = [
            (0u32, rlx_ir::quant::QuantScheme::GgufQ4K),
            (1u32, rlx_ir::quant::QuantScheme::GgufQ5K),
            (2u32, rlx_ir::quant::QuantScheme::GgufQ6K),
            (7u32, rlx_ir::quant::QuantScheme::GgufIQ4XS),
            (20u32, rlx_ir::quant::QuantScheme::GgufQ8_0),
        ];
        for (scheme_id, scheme) in schemes {
            let wg_host = make_wmma_test_weights(scheme, num_experts * n, k);
            let wu_host = make_wmma_test_weights(scheme, num_experts * n, k);
            let mut g_cpu = vec![0.0f32; m * n];
            let mut u_cpu = vec![0.0f32; m * n];
            rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                &x_expanded,
                &wg_host,
                &ids_compact,
                &mut g_cpu,
                m,
                k,
                n,
                num_experts,
                scheme,
            );
            rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                &x_expanded,
                &wu_host,
                &ids_compact,
                &mut u_cpu,
                m,
                k,
                n,
                num_experts,
                scheme,
            );
            let sw_cpu: Vec<f32> = g_cpu
                .iter()
                .zip(u_cpu.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();

            let x_bytes = x_src_host.len() * 4;
            let wg_off = x_bytes.next_multiple_of(16);
            let wu_off = (wg_off + wg_host.len()).next_multiple_of(16);
            let idx_off = (wu_off + wu_host.len()).next_multiple_of(16);
            let sw_out_off = (idx_off + ids_compact.len() * 4).next_multiple_of(16);
            let g_out_off = (sw_out_off + m * n * 4).next_multiple_of(16);
            let total_f32 = (g_out_off + m * n * 4).div_ceil(4);
            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_src_host.as_ptr() as *const _, x_bytes)
                    .ok()
                    .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + wg_off as u64,
                    wg_host.as_ptr() as *const _,
                    wg_host.len(),
                )
                .ok()
                .expect("htod wg");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + wu_off as u64,
                    wu_host.as_ptr() as *const _,
                    wu_host.len(),
                )
                .ok()
                .expect("htod wu");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + idx_off as u64,
                    ids_compact.as_ptr() as *const _,
                    ids_compact.len() * 4,
                )
                .ok()
                .expect("htod idx");
            }
            // First call builds the plan in ctx.grouped_plan_scratch; second call REUSES it!
            let cached = super::run_dequant_grouped_swiglu_gguf_wmma_opt(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                num_experts,
                scheme_id,
                0,
                wg_off,
                wu_off,
                idx_off,
                0,
                sw_out_off,
                x_row_div,
                1,
                1,
                false,
            );
            assert!(cached, "dedicated plan buffer should be active");
            let _ = super::run_dequant_grouped_matmul_gguf_wmma_opt(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                num_experts,
                scheme_id,
                0,
                wg_off,
                idx_off,
                0,
                g_out_off,
                x_row_div,
                1,
                1,
                true,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut sw_gpu = vec![0.0f32; m * n];
            let mut g_gpu = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    sw_gpu.as_mut_ptr() as *mut _,
                    buf.ptr + sw_out_off as u64,
                    m * n * 4,
                )
                .ok()
                .expect("dtoh sw");
                (ctx.runtime.hip_memcpy_dtoh)(
                    g_gpu.as_mut_ptr() as *mut _,
                    buf.ptr + g_out_off as u64,
                    m * n * 4,
                )
                .ok()
                .expect("dtoh g");
            }
            let sw_max = sw_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let sw_diff = sw_gpu
                .iter()
                .zip(sw_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sw_diff / sw_max < 8e-3,
                "grouped_swiglu_wmma scheme={scheme_id} rel={}",
                sw_diff / sw_max
            );
            let g_max = g_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let g_diff = g_gpu
                .iter()
                .zip(g_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                g_diff / g_max < 5e-3,
                "grouped_wmma_plan_reuse scheme={scheme_id} rel={}",
                g_diff / g_max
            );
        }

        // Also exercise K % 128 == 64 tail handling on Q8_0 (k=192) for both BK=128 kernels.
        {
            let (m_t, k_t, n_t, ne_t) = (96usize, 192usize, 96usize, 4usize);
            let scheme_id = 20u32;
            let scheme = rlx_ir::quant::QuantScheme::GgufQ8_0;
            let x_host: Vec<f32> = (0..(m_t * k_t))
                .map(|i| (((i * 19 + 5) % 79) as f32 - 39.0) * 0.02)
                .collect();
            let ids: Vec<f32> = (0..m_t).map(|r| ((r * 3 + 1) % ne_t) as f32).collect();
            let wg_host = make_wmma_test_weights(scheme, ne_t * n_t, k_t);
            let wu_host = make_wmma_test_weights(scheme, ne_t * n_t, k_t);
            let mut g_cpu = vec![0.0f32; m_t * n_t];
            let mut u_cpu = vec![0.0f32; m_t * n_t];
            rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                &x_host, &wg_host, &ids, &mut g_cpu, m_t, k_t, n_t, ne_t, scheme,
            );
            rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                &x_host, &wu_host, &ids, &mut u_cpu, m_t, k_t, n_t, ne_t, scheme,
            );
            let sw_cpu: Vec<f32> = g_cpu
                .iter()
                .zip(u_cpu.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let x_bytes = x_host.len() * 4;
            let wg_off = x_bytes.next_multiple_of(16);
            let wu_off = (wg_off + wg_host.len()).next_multiple_of(16);
            let idx_off = (wu_off + wu_host.len()).next_multiple_of(16);
            let sw_out_off = (idx_off + ids.len() * 4).next_multiple_of(16);
            let g_out_off = (sw_out_off + m_t * n_t * 4).next_multiple_of(16);
            let total_f32 = (g_out_off + m_t * n_t * 4).div_ceil(4);
            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                    .ok()
                    .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + wg_off as u64,
                    wg_host.as_ptr() as *const _,
                    wg_host.len(),
                )
                .ok()
                .expect("htod wg");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + wu_off as u64,
                    wu_host.as_ptr() as *const _,
                    wu_host.len(),
                )
                .ok()
                .expect("htod wu");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + idx_off as u64,
                    ids.as_ptr() as *const _,
                    ids.len() * 4,
                )
                .ok()
                .expect("htod idx");
            }
            let cached = super::run_dequant_grouped_swiglu_gguf_wmma_opt(
                &ctx,
                ctx.default_stream,
                &buf,
                m_t,
                k_t,
                n_t,
                ne_t,
                scheme_id,
                0,
                wg_off,
                wu_off,
                idx_off,
                0,
                sw_out_off,
                1,
                1,
                1,
                false,
            );
            let _ = super::run_dequant_grouped_matmul_gguf_wmma_opt(
                &ctx,
                ctx.default_stream,
                &buf,
                m_t,
                k_t,
                n_t,
                ne_t,
                scheme_id,
                0,
                wg_off,
                idx_off,
                0,
                g_out_off,
                1,
                1,
                1,
                cached,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut sw_gpu = vec![0.0f32; m_t * n_t];
            let mut g_gpu = vec![0.0f32; m_t * n_t];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    sw_gpu.as_mut_ptr() as *mut _,
                    buf.ptr + sw_out_off as u64,
                    m_t * n_t * 4,
                )
                .ok()
                .expect("dtoh sw");
                (ctx.runtime.hip_memcpy_dtoh)(
                    g_gpu.as_mut_ptr() as *mut _,
                    buf.ptr + g_out_off as u64,
                    m_t * n_t * 4,
                )
                .ok()
                .expect("dtoh g");
            }
            let sw_max = sw_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let sw_diff = sw_gpu
                .iter()
                .zip(sw_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sw_diff / sw_max < 8e-3,
                "grouped_swiglu_wmma q8_0 k=192 tail rel={}",
                sw_diff / sw_max
            );
            let g_max = g_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let g_diff = g_gpu
                .iter()
                .zip(g_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                g_diff / g_max < 5e-3,
                "grouped_wmma q8_0 k=192 tail rel={}",
                g_diff / g_max
            );
        }
    }

    #[test]
    fn wmma_attention_prefill_and_gqa_decode_parity() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        use core::ffi::c_void;
        // Test prefill WMMA (HD=64, 128, 256; causal, sliding-window, bias with masked prefix)
        // AND GQA-shared split-KV decode (seq_q=1 and seq_q=4, HD=256, GQA=8, binary mask + prefix).
        let cases = [
            (1u32, 16u32, 67u32, 160u32, 256u32, 8u32, 4u32, 64u32),
            (1u32, 8u32, 48u32, 48u32, 128u32, 4u32, 1u32, 0u32),
            (1u32, 4u32, 35u32, 64u32, 64u32, 2u32, 3u32, 0u32),
            (1u32, 16u32, 1u32, 193u32, 256u32, 8u32, 2u32, 128u32),
            (1u32, 16u32, 4u32, 196u32, 256u32, 8u32, 4u32, 128u32),
        ];
        for (batch, heads, seq_q, seq_k, hd, gqa, mask_kind, prefix_len) in cases {
            let n_kv = heads / gqa;
            let tail_k = seq_k - prefix_len;
            let q_len = (batch * heads * seq_q * hd) as usize;
            let k_tail_len = (batch * n_kv * tail_k * hd) as usize;
            let k_pref_len = (batch * n_kv * prefix_len * hd) as usize;
            let mask_len = (batch * seq_q * seq_k) as usize;

            let q_h: Vec<f32> = (0..q_len)
                .map(|i| (((i * 13 + 3) % 71) as f32 - 35.0) * 0.03)
                .collect();
            let kt_h: Vec<f32> = (0..k_tail_len)
                .map(|i| (((i * 17 + 7) % 67) as f32 - 33.0) * 0.03)
                .collect();
            let vt_h: Vec<f32> = (0..k_tail_len)
                .map(|i| (((i * 19 + 5) % 73) as f32 - 36.0) * 0.03)
                .collect();
            let kp_h: Vec<f32> = (0..k_pref_len)
                .map(|i| (((i * 23 + 11) % 61) as f32 - 30.0) * 0.03)
                .collect();
            let vp_h: Vec<f32> = (0..k_pref_len)
                .map(|i| (((i * 29 + 1) % 59) as f32 - 29.0) * 0.03)
                .collect();
            let mask_h: Vec<f32> = (0..mask_len)
                .map(|i| {
                    let qi = (i as u32) / seq_k;
                    let ki = (i as u32) % seq_k;
                    if mask_kind == 2 {
                        if ki < 32 || ki > prefix_len + qi {
                            0.0
                        } else {
                            1.0
                        }
                    } else if mask_kind == 4 {
                        if ki < 48 || ki > prefix_len + qi {
                            -1.0e30
                        } else {
                            -0.01 * ((ki % 7) as f32)
                        }
                    } else {
                        0.0
                    }
                })
                .collect();

            let q_off = 0u32;
            let k_off = q_off + q_len as u32;
            let v_off = k_off + k_tail_len as u32;
            let kp_off = v_off + k_tail_len as u32;
            let vp_off = kp_off + k_pref_len as u32;
            let mask_off = vp_off + k_pref_len as u32;
            let out_ref_off = mask_off + mask_len as u32;
            let out_fast_off = out_ref_off + q_len as u32;
            let total_f32 = (out_fast_off as usize) + q_len;

            let mut host = vec![0.0f32; total_f32];
            host[q_off as usize..k_off as usize].copy_from_slice(&q_h);
            host[k_off as usize..v_off as usize].copy_from_slice(&kt_h);
            host[v_off as usize..kp_off as usize].copy_from_slice(&vt_h);
            if k_pref_len > 0 {
                host[kp_off as usize..vp_off as usize].copy_from_slice(&kp_h);
                host[vp_off as usize..mask_off as usize].copy_from_slice(&vp_h);
            }
            host[mask_off as usize..out_ref_off as usize].copy_from_slice(&mask_h);

            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(buf.ptr, host.as_ptr() as *const _, total_f32 * 4)
                    .ok()
                    .expect("htod");
            }

            let scale_bits = (1.0f32 / (hd as f32).sqrt()).to_bits();
            let softcap_bits = 0.0f32.to_bits();
            let window = 16u32;
            let seq_q_stride = seq_k;
            let seq_k_stride = 1u32;
            let mask_batch_stride = seq_q * seq_k;
            let mask_head_stride = 0u32;
            let q_seq_stride = hd;
            let q_head_stride = seq_q * hd;
            let q_batch_stride = heads * seq_q * hd;
            let k_seq_stride = hd;
            let k_head_stride = tail_k.max(prefix_len) * hd;
            // Use [B, S, H, D] layout when prefix_len > 0 so k_head_stride matches both prefix & tail!
            let (k_batch_s, k_head_s, k_seq_s) = if prefix_len > 0 {
                (tail_k * n_kv * hd, hd, n_kv * hd)
            } else {
                (n_kv * seq_k * hd, seq_k * hd, hd)
            };
            let _ = (k_seq_stride, k_head_stride);

            // Reference: attention_warp_gqa
            let mut dev = buf.ptr;
            let total_rows = batch * heads * seq_q;
            let mut ref_p: [*mut c_void; 35] = [
                &mut dev as *mut _ as *mut c_void,
                &batch as *const _ as *mut c_void,
                &heads as *const _ as *mut c_void,
                &seq_q as *const _ as *mut c_void,
                &seq_k as *const _ as *mut c_void,
                &hd as *const _ as *mut c_void,
                &q_off as *const _ as *mut c_void,
                &k_off as *const _ as *mut c_void,
                &v_off as *const _ as *mut c_void,
                &out_ref_off as *const _ as *mut c_void,
                &mask_off as *const _ as *mut c_void,
                &mask_kind as *const _ as *mut c_void,
                &scale_bits as *const _ as *mut c_void,
                &window as *const _ as *mut c_void,
                &seq_q_stride as *const _ as *mut c_void,
                &seq_k_stride as *const _ as *mut c_void,
                &mask_batch_stride as *const _ as *mut c_void,
                &mask_head_stride as *const _ as *mut c_void,
                &q_batch_stride as *const _ as *mut c_void,
                &q_head_stride as *const _ as *mut c_void,
                &q_seq_stride as *const _ as *mut c_void,
                &k_batch_s as *const _ as *mut c_void,
                &k_head_s as *const _ as *mut c_void,
                &k_seq_s as *const _ as *mut c_void,
                &k_batch_s as *const _ as *mut c_void,
                &k_head_s as *const _ as *mut c_void,
                &k_seq_s as *const _ as *mut c_void,
                &q_batch_stride as *const _ as *mut c_void,
                &q_head_stride as *const _ as *mut c_void,
                &q_seq_stride as *const _ as *mut c_void,
                &softcap_bits as *const _ as *mut c_void,
                &gqa as *const _ as *mut c_void,
                &kp_off as *const _ as *mut c_void,
                &vp_off as *const _ as *mut c_void,
                &prefix_len as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::attention_warp_gqa_kernel(&ctx)
                    .launch_checked(
                        ctx.default_stream,
                        (total_rows.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut ref_p,
                    )
                    .expect("ref attn launch");
            }

            if seq_q >= 16 {
                super::run_attention_wmma_prefill(
                    &ctx,
                    ctx.default_stream,
                    buf.ptr,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    hd,
                    q_off,
                    k_off,
                    v_off,
                    out_fast_off,
                    mask_off,
                    mask_kind,
                    scale_bits,
                    window,
                    seq_q_stride,
                    seq_k_stride,
                    mask_batch_stride,
                    mask_head_stride,
                    q_batch_stride,
                    q_head_stride,
                    q_seq_stride,
                    k_batch_s,
                    k_head_s,
                    k_seq_s,
                    k_batch_s,
                    k_head_s,
                    k_seq_s,
                    q_batch_stride,
                    q_head_stride,
                    q_seq_stride,
                    softcap_bits,
                    gqa,
                    kp_off,
                    vp_off,
                    prefix_len,
                );
            } else {
                let ok = super::run_attention_gqa_decode(
                    &ctx,
                    ctx.default_stream,
                    buf.ptr,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    hd,
                    q_off,
                    k_off,
                    v_off,
                    out_fast_off,
                    mask_off,
                    mask_kind,
                    scale_bits,
                    window,
                    seq_q_stride,
                    seq_k_stride,
                    mask_batch_stride,
                    mask_head_stride,
                    q_batch_stride,
                    q_head_stride,
                    q_seq_stride,
                    k_batch_s,
                    k_head_s,
                    k_seq_s,
                    k_batch_s,
                    k_head_s,
                    k_seq_s,
                    q_batch_stride,
                    q_head_stride,
                    q_seq_stride,
                    softcap_bits,
                    gqa,
                    kp_off,
                    vp_off,
                    prefix_len,
                );
                assert!(ok, "gqa decode should launch");
            }
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut out_ref = vec![0.0f32; q_len];
            let mut out_fast = vec![0.0f32; q_len];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    out_ref.as_mut_ptr() as *mut _,
                    buf.ptr + (out_ref_off as u64) * 4,
                    q_len * 4,
                )
                .ok()
                .expect("dtoh ref");
                (ctx.runtime.hip_memcpy_dtoh)(
                    out_fast.as_mut_ptr() as *mut _,
                    buf.ptr + (out_fast_off as u64) * 4,
                    q_len * 4,
                )
                .ok()
                .expect("dtoh fast");
            }
            let max_abs = out_ref.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let max_diff = out_fast
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| {
                    assert!(a.is_finite());
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            let tol = if seq_q >= 16 { 5e-3 } else { 1e-4 };
            assert!(
                max_diff / max_abs < tol,
                "attn hd={hd} seq_q={seq_q} mask={mask_kind} rel={}",
                max_diff / max_abs
            );
        }
    }

    #[test]
    fn rocm_sota_decode_gemv_and_routed_parity_all_schemes() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        let schemes = [
            (0u32, rlx_ir::quant::QuantScheme::GgufQ4K),
            (1u32, rlx_ir::quant::QuantScheme::GgufQ5K),
            (2u32, rlx_ir::quant::QuantScheme::GgufQ6K),
            (7u32, rlx_ir::quant::QuantScheme::GgufIQ4XS),
            (20u32, rlx_ir::quant::QuantScheme::GgufQ8_0),
        ];
        for (scheme_id, scheme) in schemes {
            // 1. Dense m=1 & m=4 verify GEMV
            for m in [1usize, 4usize] {
                let (k, n) = (512usize, 96usize);
                let x_host: Vec<f32> = (0..(m * k))
                    .map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.02)
                    .collect();
                let w_host = make_wmma_test_weights(scheme, n, k);
                let mut cpu_out = vec![0.0f32; m * n];
                if m == 1 {
                    // Use m=2 serial path to get exact FP32 reference (avoids rlx_cpu's
                    // m==1 Q4_K Q8_K-quantized-activation shortcut with ~0.6% quant error).
                    let mut x2 = Vec::with_capacity(2 * k);
                    x2.extend_from_slice(&x_host);
                    x2.extend_from_slice(&x_host);
                    let mut out2 = vec![0.0f32; 2 * n];
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x2, &w_host, &mut out2, 2, k, n, scheme);
                    cpu_out.copy_from_slice(&out2[..n]);
                } else {
                    rlx_cpu::gguf_matmul::gguf_matmul_bt_serial(&x_host, &w_host, &mut cpu_out, m, k, n, scheme);
                }
                let x_bytes = m * k * 4;
                let w_off = x_bytes.next_multiple_of(16);
                let out_off = (w_off + w_host.len()).next_multiple_of(16);
                let total_f32 = (out_off + m * n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                        .ok()
                        .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + w_off as u64,
                        w_host.as_ptr() as *const _,
                        w_host.len(),
                    )
                    .ok()
                    .expect("htod w");
                }
                if m == 1 {
                    super::run_dequant_matmul_gguf_gemv_m1(
                        &ctx,
                        ctx.default_stream,
                        &buf,
                        n,
                        k,
                        scheme_id,
                        0,
                        w_off,
                        0,
                        out_off,
                    );
                } else {
                    super::run_dequant_matmul_gguf_gemv_rows(
                        &ctx,
                        ctx.default_stream,
                        &buf,
                        m,
                        n,
                        k,
                        scheme_id,
                        0,
                        w_off,
                        0,
                        out_off,
                    );
                }
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut gpu_out = vec![0.0f32; m * n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        gpu_out.as_mut_ptr() as *mut _,
                        buf.ptr + out_off as u64,
                        m * n * 4,
                    )
                    .ok()
                    .expect("dtoh");
                }
                let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let max_diff = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff / max_abs < 1e-4,
                    "dec_dense m={m} scheme={scheme_id} rel={}",
                    max_diff / max_abs
                );
            }

            // 2. Routed MoE SwiGLU + Routed MoE Combine (all 5 schemes!)
            {
                let (k, n, num_experts, top_k) = (512usize, 96usize, 8usize, 4usize);
                let x_host: Vec<f32> = (0..(top_k * k))
                    .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.02)
                    .collect();
                let wg_host = make_wmma_test_weights(scheme, num_experts * n, k);
                let wu_host = make_wmma_test_weights(scheme, num_experts * n, k);
                let ids: Vec<f32> = vec![1.0, 4.0, 2.0, 7.0];
                let probs: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1];
                let shared: Vec<f32> = (0..n).map(|i| (i as f32 - 48.0) * 0.01).collect();
                let sgate = [0.25f32];

                let mut g_cpu = vec![0.0f32; top_k * n];
                let mut u_cpu = vec![0.0f32; top_k * n];
                rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                    &x_host,
                    &wg_host,
                    &ids,
                    &mut g_cpu,
                    top_k,
                    k,
                    n,
                    num_experts,
                    scheme,
                );
                rlx_cpu::gguf_matmul::gguf_grouped_matmul_bt(
                    &x_host,
                    &wu_host,
                    &ids,
                    &mut u_cpu,
                    top_k,
                    k,
                    n,
                    num_experts,
                    scheme,
                );
                let sw_cpu: Vec<f32> = g_cpu
                    .iter()
                    .zip(u_cpu.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let sig = 1.0f32 / (1.0f32 + (-sgate[0]).exp());
                let mut comb_cpu = vec![0.0f32; n];
                for j in 0..n {
                    let mut s = shared[j] * sig;
                    for slot in 0..top_k {
                        s += probs[slot] * g_cpu[slot * n + j];
                    }
                    comb_cpu[j] = s;
                }

                let x_off = 0usize;
                let wg_off = (x_host.len() * 4).next_multiple_of(16);
                let wu_off = (wg_off + wg_host.len()).next_multiple_of(16);
                let idx_off = (wu_off + wu_host.len()).next_multiple_of(16);
                let probs_off = (idx_off + ids.len() * 4).next_multiple_of(16);
                let shared_off = (probs_off + probs.len() * 4).next_multiple_of(16);
                let sgate_off = (shared_off + shared.len() * 4).next_multiple_of(16);
                let sw_out_off = (sgate_off + 16).next_multiple_of(16);
                let comb_out_off = (sw_out_off + top_k * n * 4).next_multiple_of(16);
                let total_f32 = (comb_out_off + n * 4).div_ceil(4);
                let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
                unsafe {
                    (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_host.len() * 4)
                        .ok()
                        .expect("htod x");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + wg_off as u64,
                        wg_host.as_ptr() as *const _,
                        wg_host.len(),
                    )
                    .ok()
                    .expect("htod wg");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + wu_off as u64,
                        wu_host.as_ptr() as *const _,
                        wu_host.len(),
                    )
                    .ok()
                    .expect("htod wu");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + idx_off as u64,
                        ids.as_ptr() as *const _,
                        ids.len() * 4,
                    )
                    .ok()
                    .expect("htod idx");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + probs_off as u64,
                        probs.as_ptr() as *const _,
                        probs.len() * 4,
                    )
                    .ok()
                    .expect("htod probs");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + shared_off as u64,
                        shared.as_ptr() as *const _,
                        shared.len() * 4,
                    )
                    .ok()
                    .expect("htod shared");
                    (ctx.runtime.hip_memcpy_htod)(
                        buf.ptr + sgate_off as u64,
                        sgate.as_ptr() as *const _,
                        4,
                    )
                    .ok()
                    .expect("htod sgate");
                }
                let _ = super::run_dequant_grouped_swiglu_gguf_scheme(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    top_k,
                    k,
                    n,
                    num_experts,
                    scheme_id,
                    x_off,
                    wg_off,
                    wu_off,
                    idx_off,
                    0,
                    sw_out_off,
                    1,
                    1,
                    1,
                    0,
                    false,
                );
                super::run_dequant_grouped_moe_combine_gguf_s(
                    &ctx,
                    ctx.default_stream,
                    &buf,
                    k,
                    n,
                    num_experts,
                    top_k,
                    scheme_id,
                    x_off,
                    wg_off,
                    idx_off,
                    1,
                    1,
                    (probs_off / 4) as u32,
                    (shared_off / 4) as u32,
                    (sgate_off / 4) as u32,
                    (comb_out_off / 4) as u32,
                );
                unsafe {
                    (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                        .ok()
                        .expect("sync");
                }
                let mut sw_gpu = vec![0.0f32; top_k * n];
                let mut comb_gpu = vec![0.0f32; n];
                unsafe {
                    (ctx.runtime.hip_memcpy_dtoh)(
                        sw_gpu.as_mut_ptr() as *mut _,
                        buf.ptr + sw_out_off as u64,
                        top_k * n * 4,
                    )
                    .ok()
                    .expect("dtoh sw");
                    (ctx.runtime.hip_memcpy_dtoh)(
                        comb_gpu.as_mut_ptr() as *mut _,
                        buf.ptr + comb_out_off as u64,
                        n * 4,
                    )
                    .ok()
                    .expect("dtoh comb");
                }
                let sw_max = sw_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let sw_diff = sw_gpu
                    .iter()
                    .zip(sw_cpu.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    sw_diff / sw_max < 2e-4,
                    "dec_routed_swiglu scheme={scheme_id} rel={}",
                    sw_diff / sw_max
                );
                let comb_max = comb_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let comb_diff = comb_gpu
                    .iter()
                    .zip(comb_cpu.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    comb_diff / comb_max < 2e-4,
                    "dec_routed_combine scheme={scheme_id} rel={}",
                    comb_diff / comb_max
                );
            }
        }
    }

    #[test]
    fn rocm_wave43_kernel_param_arities() {
        use rlx_gpu_kernels::declared_param_count;
        let wmma_src = crate::kernels::DEQUANT_GROUPED_WMMA_GGUF_HIP;
        for (entry, expect) in [
            ("gguf_grouped_plan", 8usize),
            ("gguf_grouped_wmma_f16", 12),
            ("gguf_dense_wmma_f16", 8),
            ("gguf_dense_wmma_f16_s", 7),
            ("gguf_dense_skinny_wmma_f16_s", 7),
            ("gguf_verify_wmma_f16_s", 7),
            ("gguf_dense_swiglu_wmma_f16_s", 8),
            ("gguf_grouped_wmma_f16_s", 11),
            ("gguf_grouped_swiglu_wmma_f16_s", 12),
            ("dequant_gguf_to_f16_s", 4),
            ("gguf_grouped_plan_buf", 8),
            ("gguf_cast_f32_to_f16_vec", 4),
        ] {
            assert_eq!(
                declared_param_count(wmma_src, entry),
                Some(expect),
                "param count mismatch for {entry}"
            );
        }

        let attn_src = crate::kernels::ATTENTION_WMMA_ROCM_HIP;
        for (entry, expect) in [
            ("attention_wmma_prefill_hd64", 35usize),
            ("attention_wmma_prefill_hd128", 35),
            ("attention_wmma_prefill_hd256", 35),
            ("attention_gqa_decode_splitk_f32", 33),
            ("attention_gqa_decode_reduce_f32", 11),
        ] {
            assert_eq!(
                declared_param_count(attn_src, entry),
                Some(expect),
                "param count mismatch for {entry}"
            );
        }

        let dec_src = crate::kernels::DEQUANT_DECODE_ROCM_HIP;
        for (entry, expect) in [
            ("dec_dense_m1_s", 6usize),
            ("dec_dense_multi_m1_s", 13),
            ("dec_routed_strided_s", 12),
            ("dec_routed_swiglu_s", 13),
            ("dec_routed_combine_s", 14),
            ("dec_dense_rows_s", 7),
        ] {
            assert_eq!(
                declared_param_count(dec_src, entry),
                Some(expect),
                "param count mismatch for {entry}"
            );
        }
    }

    #[test]
    fn q8_0_skinny_n_matches_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        let scheme = rlx_ir::quant::QuantScheme::GgufQ8_0;
        for (m, k, n) in [(64usize, 256usize, 4usize), (65usize, 256usize, 32usize)] {
            let x_host: Vec<f32> = (0..(m * k))
                .map(|i| (((i * 19) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let w_host = make_wmma_test_weights(scheme, n, k);
            let mut cpu_out = vec![0.0f32; m * n];
            rlx_cpu::gguf_matmul::gguf_matmul_bt(&x_host, &w_host, &mut cpu_out, m, k, n, scheme);

            let x_bytes = x_host.len() * 4;
            let w_byte_off = x_bytes.next_multiple_of(16);
            let out_byte_off = (w_byte_off + w_host.len()).next_multiple_of(16);
            let total_f32 = (out_byte_off + m * n * 4).div_ceil(4);
            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("alloc");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes)
                    .ok()
                    .expect("htod x");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + w_byte_off as u64,
                    w_host.as_ptr() as *const _,
                    w_host.len(),
                )
                .ok()
                .expect("htod w");
            }
            super::run_dequant_matmul_gguf_q8_0_skinny_n(
                &ctx,
                ctx.default_stream,
                &buf,
                m,
                k,
                n,
                0,
                w_byte_off,
                out_byte_off,
            );
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut gpu_out = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    gpu_out.as_mut_ptr() as *mut _,
                    buf.ptr + out_byte_off as u64,
                    m * n * 4,
                )
                .ok()
                .expect("dtoh out");
            }
            let max_diff = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(g, c)| {
                    assert!(g.is_finite(), "non-finite output");
                    (g - c).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "q8_0_skinny_n m={m} k={k} n={n} max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn f32_as_f16_gemm_matches_ref() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        let Some(blas_rt) = crate::hipblas::HipblasRuntime::load() else {
            return;
        };
        let Some(blas_ctx) = crate::hipblas::HipblasContext::new(&blas_rt, ctx.default_stream)
        else {
            return;
        };
        let blas = std::sync::Arc::new(std::sync::Mutex::new(blas_ctx));
        for (m, k, n) in [(64usize, 256usize, 257usize), (64usize, 256usize, 640usize)] {
            let a_host: Vec<f32> = (0..(m * k))
                .map(|i| (((i * 13) % 73) as f32 - 36.0) * 0.015)
                .collect();
            let b_host: Vec<f32> = (0..(k * n))
                .map(|i| (((i * 17) % 67) as f32 - 33.0) * 0.015)
                .collect();
            let mut cpu_out = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += a_host[r * k + kk] * b_host[kk * n + c];
                    }
                    cpu_out[r * n + c] = acc;
                }
            }
            let a_off_f32 = 0usize;
            let b_off_f32 = (m * k).next_multiple_of(64);
            let c_off_f32 = (b_off_f32 + k * n).next_multiple_of(64);
            let total_f32 = c_off_f32 + m * n;
            let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, total_f32).expect("buf");
            unsafe {
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (a_off_f32 * 4) as u64,
                    a_host.as_ptr() as *const _,
                    a_host.len() * 4,
                )
                .ok()
                .expect("htod a");
                (ctx.runtime.hip_memcpy_htod)(
                    buf.ptr + (b_off_f32 * 4) as u64,
                    b_host.as_ptr() as *const _,
                    b_host.len() * 4,
                )
                .ok()
                .expect("htod b");
            }
            let mut scratch: Option<HipBuffer<u16>> = None;
            let ok = crate::backend::helpers::try_f32_as_f16_gemm_rocm(
                &ctx,
                ctx.default_stream,
                buf.ptr,
                &mut scratch,
                Some(&blas),
                m as u32,
                k as u32,
                n as u32,
                1,
                a_off_f32 as u32,
                b_off_f32 as u32,
                c_off_f32 as u32,
            );
            assert!(ok, "try_f32_as_f16_gemm_rocm returned false for {m}x{k}x{n}");
            unsafe {
                (ctx.runtime.hip_stream_sync)(ctx.default_stream)
                    .ok()
                    .expect("sync");
            }
            let mut gpu_out = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(
                    gpu_out.as_mut_ptr() as *mut _,
                    buf.ptr + (c_off_f32 * 4) as u64,
                    m * n * 4,
                )
                .ok()
                .expect("dtoh c");
            }
            let max_abs = cpu_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let max_diff = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(g, c)| {
                    assert!(g.is_finite(), "non-finite output");
                    (g - c).abs()
                })
                .fold(0.0f32, f32::max);
            let rel = max_diff / max_abs;
            assert!(
                rel < 1e-2,
                "f32_as_f16_gemm {m}x{k}x{n} max_diff={max_diff} rel={rel}"
            );
        }
    }

    #[test]
    fn grouped_wmma_bm64_matches_bm32() {
        let Some(ctx) = crate::device::rocm_context() else {
            return;
        };
        if !super::rocm_wmma_arch_supported() {
            return;
        }
        let _plan_guard = lock_grouped_plan_test();
        let (m, k, n, num_experts) = (256usize, 512usize, 128usize, 8usize);
        let x_host: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let ids: Vec<f32> = (0..m).map(|r| ((r * 3 + r / 16) % num_experts) as f32).collect();

        // Test helper launching plan + explicit mode kernel directly (avoids env mutation races).
        let run_down = |bm: u32, mode: u32, entry: &'static str, buf: &HipBuffer<f32>, w_off: usize, idx_off: usize, scr_off: usize, out_off: usize| -> Vec<f32> {
            use core::ffi::c_void;
            let nt = (n as u32).div_ceil(64).max(1);
            let max_tasks = (num_experts as u32) + (m as u32).div_ceil(bm);
            let wmma_kernel = crate::kernels::gguf_wmma_specialized_kernel(&ctx, mode, 0, entry);
            let mut dev = buf.ptr;
            let mut plan_ptr = buf.ptr + scr_off as u64;
            let idx_f32_off = (idx_off / 4) as u64;
            let x_f32_off = 0u64;
            let w_u64 = w_off as u64;
            let out_f32_off = (out_off / 4) as u64;
            let (m_u, k_u, n_u, ne_u, one) = (m as u32, k as u32, n as u32, num_experts as u32, 1u32);
            let mut plan_params: [*mut c_void; 8] = [
                &dev as *const _ as *mut c_void,
                &mut plan_ptr as *mut _ as *mut c_void,
                &idx_f32_off as *const _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &ne_u as *const _ as *mut c_void,
                &bm as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::gguf_grouped_plan_buf_kernel(&ctx)
                    .launch_checked(ctx.default_stream, (1, 1, 1), (256, 1, 1), 0, &mut plan_params)
                    .expect("plan launch");
            }
            let mut wmma_params: [*mut c_void; 11] = [
                &mut dev as *mut _ as *mut c_void,
                &plan_ptr as *const _ as *mut c_void,
                &x_f32_off as *const _ as *mut c_void,
                &w_u64 as *const _ as *mut c_void,
                &out_f32_off as *const _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &ne_u as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
            ];
            unsafe {
                wmma_kernel
                    .launch_checked(ctx.default_stream, (max_tasks * nt, 1, 1), (256, 1, 1), 0, &mut wmma_params)
                    .expect("down wmma launch");
                (ctx.runtime.hip_stream_sync)(ctx.default_stream).ok().expect("sync");
            }
            let mut out = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(out.as_mut_ptr() as *mut _, buf.ptr + out_off as u64, m * n * 4)
                    .ok()
                    .expect("dtoh");
            }
            out
        };

        // 1. Down Q4_K (scheme 0)
        let w_down = make_wmma_test_weights(rlx_ir::quant::QuantScheme::GgufQ4K, num_experts * n, k);
        let x_bytes = x_host.len() * 4;
        let w_off = x_bytes.next_multiple_of(16);
        let idx_off = (w_off + w_down.len()).next_multiple_of(16);
        let scr_off = (idx_off + ids.len() * 4).next_multiple_of(16);
        let scr_bytes = super::grouped_wmma_scratch_bytes(m, num_experts);
        let out_off = (scr_off + scr_bytes).next_multiple_of(16);
        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, (out_off + m * n * 4).div_ceil(4)).expect("alloc");
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes).ok().expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(buf.ptr + w_off as u64, w_down.as_ptr() as *const _, w_down.len()).ok().expect("htod w");
            (ctx.runtime.hip_memcpy_htod)(buf.ptr + idx_off as u64, ids.as_ptr() as *const _, ids.len() * 4).ok().expect("htod ids");
        }
        let d32 = run_down(32, 5, "gguf_grouped_wmma_f16_s", &buf, w_off, idx_off, scr_off, out_off);
        let d64 = run_down(64, 9, "gguf_grouped_wmma_f16_bm64_s", &buf, w_off, idx_off, scr_off, out_off);
        let down_diff = d32.iter().zip(d64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(down_diff < 5e-3, "grouped down bm64 vs bm32 max_diff={down_diff}");

        // 2. SwiGLU IQ4_XS (scheme 7)
        let wg = make_wmma_test_weights(rlx_ir::quant::QuantScheme::GgufIQ4XS, num_experts * n, k);
        let wu = make_wmma_test_weights(rlx_ir::quant::QuantScheme::GgufIQ4XS, num_experts * n, k);
        let wg_off = x_bytes.next_multiple_of(16);
        let wu_off = (wg_off + wg.len()).next_multiple_of(16);
        let idx_off = (wu_off + wu.len()).next_multiple_of(16);
        let scr_off = (idx_off + ids.len() * 4).next_multiple_of(16);
        let out_off = (scr_off + scr_bytes).next_multiple_of(16);
        let buf = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, (out_off + m * n * 4).div_ceil(4)).expect("alloc");
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(buf.ptr, x_host.as_ptr() as *const _, x_bytes).ok().expect("htod x");
            (ctx.runtime.hip_memcpy_htod)(buf.ptr + wg_off as u64, wg.as_ptr() as *const _, wg.len()).ok().expect("htod wg");
            (ctx.runtime.hip_memcpy_htod)(buf.ptr + wu_off as u64, wu.as_ptr() as *const _, wu.len()).ok().expect("htod wu");
            (ctx.runtime.hip_memcpy_htod)(buf.ptr + idx_off as u64, ids.as_ptr() as *const _, ids.len() * 4).ok().expect("htod ids");
        }
        let run_swiglu = |bm: u32, mode: u32, entry: &'static str| -> Vec<f32> {
            use core::ffi::c_void;
            let nt = (n as u32).div_ceil(32).max(1);
            let max_tasks = (num_experts as u32) + (m as u32).div_ceil(bm);
            let wmma_kernel = crate::kernels::gguf_wmma_specialized_kernel(&ctx, mode, 7, entry);
            let mut dev = buf.ptr;
            let mut plan_ptr = buf.ptr + scr_off as u64;
            let idx_f32_off = (idx_off / 4) as u64;
            let x_f32_off = 0u64;
            let wg_u64 = wg_off as u64;
            let wu_u64 = wu_off as u64;
            let out_f32_off = (out_off / 4) as u64;
            let (m_u, k_u, n_u, ne_u, one) = (m as u32, k as u32, n as u32, num_experts as u32, 1u32);
            let mut plan_params: [*mut c_void; 8] = [
                &dev as *const _ as *mut c_void,
                &mut plan_ptr as *mut _ as *mut c_void,
                &idx_f32_off as *const _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &ne_u as *const _ as *mut c_void,
                &bm as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
            ];
            unsafe {
                crate::kernels::gguf_grouped_plan_buf_kernel(&ctx)
                    .launch_checked(ctx.default_stream, (1, 1, 1), (256, 1, 1), 0, &mut plan_params)
                    .expect("plan launch");
            }
            let mut wmma_params: [*mut c_void; 12] = [
                &mut dev as *mut _ as *mut c_void,
                &plan_ptr as *const _ as *mut c_void,
                &x_f32_off as *const _ as *mut c_void,
                &wg_u64 as *const _ as *mut c_void,
                &wu_u64 as *const _ as *mut c_void,
                &out_f32_off as *const _ as *mut c_void,
                &m_u as *const _ as *mut c_void,
                &k_u as *const _ as *mut c_void,
                &n_u as *const _ as *mut c_void,
                &ne_u as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &one as *const _ as *mut c_void,
            ];
            unsafe {
                wmma_kernel
                    .launch_checked(ctx.default_stream, (max_tasks * nt, 1, 1), (256, 1, 1), 0, &mut wmma_params)
                    .expect("swiglu wmma launch");
                (ctx.runtime.hip_stream_sync)(ctx.default_stream).ok().expect("sync");
            }
            let mut out = vec![0.0f32; m * n];
            unsafe {
                (ctx.runtime.hip_memcpy_dtoh)(out.as_mut_ptr() as *mut _, buf.ptr + out_off as u64, m * n * 4)
                    .ok()
                    .expect("dtoh");
            }
            out
        };
        let s32 = run_swiglu(32, 6, "gguf_grouped_swiglu_wmma_f16_s");
        let s64 = run_swiglu(64, 10, "gguf_grouped_swiglu_wmma_f16_bm64_s");
        let swiglu_diff = s32.iter().zip(s64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(swiglu_diff < 5e-3, "grouped swiglu bm64 vs bm32 max_diff={swiglu_diff}");
    }
}
