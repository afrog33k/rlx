// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPU GGUF dequant + cuBLAS matmul for `Op::DequantMatMul` and grouped MoE
//! `Op::DequantGroupedMatMul`.
//!
//! Flow: launch `dequant_gguf` into arena scratch, then `C = X @ W^T` via
//! the shared `matmul_bt` kernel (GGUF row-major `[n,k]` weights).
//!
//! See [docs/gguf-backend-paths.md](../../../docs/gguf-backend-paths.md).

use cudarc::cublas::{CudaBlas, sys as cublas_sys};
use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use rlx_ir::{Graph, Op};
use std::sync::{Arc, Mutex};

use crate::gguf_host::scheme_from_id;
use crate::kernels::{
    dequant_gguf_kernel, dequant_matmul_gguf_g8_gemv_kernel, dequant_matmul_gguf_kernel,
    dequant_matmul_gguf_q1_gemv_kernel, dequant_matmul_gguf_q2_gemv_kernel,
    dequant_matmul_gguf_q4k_gemv_kernel, dequant_matmul_gguf_q4k_gemv_warp_kernel,
    matmul_bt_kernel, matmul_bt_tma_kernel,
};

fn slab_bytes_for(scheme: rlx_ir::quant::QuantScheme, k: usize, n: usize) -> usize {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    (k * n) / block_elems * block_bytes
}

pub fn gguf_fused_m1_env_disabled() -> bool {
    matches!(
        rlx_ir::env::var("RLX_CUDA_GGUF_FUSED_M1")
            .or_else(|| std::env::var("ORPHEUS_CUDA_GGUF_FUSED_M1").ok())
            .as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Max f32 scratch for dequantized weights `[n, k]` across all GGUF ops.
pub fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let fused_disabled = gguf_fused_m1_env_disabled();
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.is_gguf()
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // Decode GEMV (m==1, fused, scratch-free — see backend.rs) needs no
            // f32 dequant slab. Skipping it avoids reserving the multi-GiB
            // tied-embed dequant scratch (Gemma 4 12B lm_head: 3840*262144*4 =
            // 4 GiB) that would push the arena past 16 GiB VRAM and OOM.
            // When `RLX_CUDA_GGUF_FUSED_M1=0`, keep planning scratch so the
            // dequant+matmul fallback stays on-device (or host if scratch is 0).
            let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
            if !fused_disabled
                && (gguf_fused_gemv_m1_supported(scheme_id, m, k)
                    || gguf_gemv_rows_supported(scheme_id, m, k))
            {
                let splitk_bytes = if scheme_id == 20 {
                    m * n * 32 * std::mem::size_of::<f32>()
                } else {
                    0
                };
                max = max.max(splitk_bytes.max(1024 * 1024));
                continue;
            }
            if supports_gguf_dense_mma(scheme_id, m, k) {
                continue;
            }
            max = max.max(k * n * std::mem::size_of::<f32>());
        }
        // MxFp4x2 decodes into the same f32 [n,k] scratch before matmul_bt.
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.mxfp4x2_config().is_some()
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            max = max.max(k * n * std::mem::size_of::<f32>());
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
            if scheme.is_gguf() && supports_gguf_grouped_mma(scheme_id, m, k, num_experts) {
                max = max.max(grouped_mma_scratch_bytes(m, num_experts));
                continue;
            }
            if scheme.is_gguf()
                && !gguf_routed_env_disabled()
                && gguf_routed_gemv_supported(scheme_id, m, k)
            {
                if moe_dedup_enabled() {
                    max = max.max(1024 * 1024);
                }
                continue;
            }
            // dequant slab + packed input + packed output (bytes).
            max = max.max(k * n * 4 + m * k * 4 + m * n * 4);
        }
    }
    max
}

/// Fused on-device GEMV for decode (`m == 1`) on Q4_K / Q6_K / Q1_0 / Q2_0 /
/// G8_0 — matches rlx-vulkan `dequant_matmul` and rlx-cpu `gguf_matmul_bt`.
///
/// Membership here is load-bearing twice over: it selects the scratch-free
/// kernel *and* tells [`dequant_gguf_scratch_bytes`] not to reserve an
/// `[n, k]` f32 slab for the op.
pub fn gguf_fused_gemv_m1_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    if m != 1 {
        return false;
    }
    match scheme_id {
        // Q4_K / Q6_K: 256-elem super-blocks
        0 | 2 => k.is_multiple_of(256),
        // Q1_0 (Bonsai): 128-elem blocks
        24 => k.is_multiple_of(128),
        // Q2_0 (Ternary-Bonsai / Pestle factors): 128-elem blocks
        25 => k.is_multiple_of(128),
        // G8_0 (Pestle token_embd / lm_head): 32-elem blocks
        28 => k.is_multiple_of(32),
        // IQ4_XS: 256-elem blocks
        7 => k.is_multiple_of(256),
        // NVFP4: 64-elem blocks (4 UE4M3 scales + 32 nibble bytes)
        11 => k.is_multiple_of(64),
        // Q8_0: 32-elem blocks; Q5_K: 256; FP8-B128: 128 (`gguf_gemv_elem` only)
        20 => k.is_multiple_of(32),
        30 | 31 => k.is_multiple_of(128),
        1 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
        _ => false,
    }
}

/// Most activation rows [`run_dequant_matmul_gguf_gemv_rows`] takes.
pub const GGUF_GEMV_MAX_ROWS: usize = 16;

/// Whether the few-row GEMV covers `m` rows of this scheme (a speculative
/// verify step's 2–8 tokens): the element-strided kernel's schemes.
pub fn gguf_gemv_rows_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    (2..=GGUF_GEMV_MAX_ROWS).contains(&m)
        && match scheme_id {
            20 => k.is_multiple_of(32),
            11 => k.is_multiple_of(64),
            30 | 31 => k.is_multiple_of(128),
            1 | 7 => k.is_multiple_of(256),
            0 | 2 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
            _ => false,
        }
}

/// Maximum routed MoE rows handled by the capture-safe element-strided kernel.
/// 256 covers Inkling-2 (`t=32 * top_k=8 = 256`) while larger prefill chunks
/// (`m=2048/4096`) stay on cuBLAS.
pub const GGUF_ROUTED_MAX_ROWS: usize = 256;

pub fn gguf_routed_env_disabled() -> bool {
    rlx_ir::env::flag("RLX_CUDA_GGUF_ROUTED_DISABLE")
}

/// Capture-safe routed MoE GGUF GEMV support (decode `m == 1`, verify `m <= 4`,
/// or batched `top_k * rows <= 256`).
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
    !rlx_ir::env::flag("RLX_GGUF_PRECISE") && !rlx_ir::env::flag("RLX_CUDA_PARITY")
}

fn moe_dedup_enabled() -> bool {
    rlx_ir::env::var("RLX_CUDA_MOE_DEDUP").as_deref() != Some("0")
}

pub fn ride_mv_enabled() -> bool {
    !rlx_ir::env::flag("RLX_CUDA_PARITY")
        && rlx_ir::env::var("RLX_CUDA_RIDE_MV").as_deref() != Some("0")
}

pub fn gdn_fused3_enabled() -> bool {
    !rlx_ir::env::flag("RLX_CUDA_PARITY")
        && rlx_ir::env::var("RLX_CUDA_GDN_FUSED3").as_deref() != Some("0")
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_dedup_bucket(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    num_experts: usize,
    idx_byte_off: usize,
    idx_width: usize,
    idx_row_stride: usize,
    scratch_byte_off: usize,
    pad_off: u32,
    x_row_div: usize,
) {
    let m_u = m as u64;
    let ne_u = num_experts as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    let dedup_u = (scratch_byte_off / 4) as u64;
    let pad_u = pad_off as u64;
    let xdiv_u = x_row_div as u64;
    let kernel = crate::kernels::moe_dedup_bucket_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&ne_u)
        .arg(&idx_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u)
        .arg(&dedup_u)
        .arg(&pad_u)
        .arg(&xdiv_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: moe_dedup_bucket launch failed");
    }
}

/// Launch capture-safe routed MoE GGUF GEMV (`dequant_grouped_matmul_gguf_routed`).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_gguf_routed(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    debug_assert!(gguf_routed_gemv_supported(scheme_id, m, k));
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), m as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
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
        let cols_per_cta = if matches!(scheme_id, 0 | 7) && k <= 2048 && n >= 16 {
            16u32
        } else {
            8u32
        };
        let fast_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(cols_per_cta), m as u32, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&ne_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&idx_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(fast_cfg)
                .expect("rlx-cuda: fast routed MoE GGUF GEMV launch failed");
        }
        return;
    }
    let kernel = crate::kernels::dequant_grouped_matmul_gguf_routed_kernel(ctx);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&ne_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&idx_u)
        .arg(&out_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_grouped_matmul_gguf_routed launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_gguf_routed_strided(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
pub fn run_dequant_grouped_matmul_gguf_routed_strided_dedup_opt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
        let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
        let x_u = (x_byte_off / 4) as u64;
        let w_u = w_byte_off as u64;
        let dedup_u = (scratch_byte_off / 4) as u64;
        let out_u = (out_byte_off / 4) as u64;
        let x_div_u = x_row_div as u64;
        if !dedup_cached {
            launch_moe_dedup_bucket(
                ctx,
                stream,
                buffer,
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
        let kernel = crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_dedup_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(8), m as u32, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&ne_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&dedup_u)
            .arg(&out_u)
            .arg(&x_div_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: routed Q4_K k512 dedup launch failed");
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
    debug_assert!(gguf_routed_gemv_supported(scheme_id, m, k));
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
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
        let cols_per_cta = if matches!(scheme_id, 0 | 7) && k <= 2048 && n >= 16 {
            16u32
        } else {
            8u32
        };
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(cols_per_cta), m as u32, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&ne_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&idx_u)
            .arg(&out_u)
            .arg(&x_div_u)
            .arg(&idx_w_u)
            .arg(&idx_s_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: fast strided routed MoE GGUF GEMV launch failed");
        }
        return false;
    }
    let kernel = crate::kernels::dequant_grouped_matmul_gguf_routed_strided_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), m as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&ne_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&idx_u)
        .arg(&out_u)
        .arg(&scheme_id)
        .arg(&x_div_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_grouped_matmul_gguf_routed_strided launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_hc_combine_rms_norm_mix_q8_0(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let total_n = n0 + n1;
    if total_n == 0 {
        return;
    }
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
    let kernel = crate::kernels::dequant_matmul_gguf_hc_combine_rms_norm_mix_q8_0_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (total_n.div_ceil(4), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&res_u)
        .arg(&y_u)
        .arg(&inj_u)
        .arg(&gam_u)
        .arg(&cout_u)
        .arg(&nout_u)
        .arg(&n0_u)
        .arg(&n1_u)
        .arg(&w0_byte_off)
        .arg(&w1_byte_off)
        .arg(&o0_u)
        .arg(&o1_u)
        .arg(&inv_hc)
        .arg(&eps)
        .arg(&silu_scale0);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: hc_combine_rms_norm_mix_q8_0 launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_gdn_gated_rms_norm_q8_0(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let kernel = crate::kernels::dequant_matmul_gguf_gdn_gated_rms_norm_q8_0_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&scan_u)
        .arg(&z_u)
        .arg(&gam_u)
        .arg(&w_byte_off)
        .arg(&out_u)
        .arg(&head_dim)
        .arg(&eps)
        .arg(&use_sigmoid);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_matmul_gguf_gdn_gated_rms_norm_q8_0 launch failed");
    }
}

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

pub fn supports_gguf_grouped_mma(scheme_id: u32, m: usize, k: usize, num_experts: usize) -> bool {
    !rlx_ir::env::flag("RLX_CUDA_GGUF_MMA_DISABLE")
        && m >= 64
        && num_experts > 0
        && num_experts <= 512
        && match scheme_id {
            11 | 20 => k.is_multiple_of(128),
            0 | 1 | 2 | 7 => k.is_multiple_of(256),
            _ => false,
        }
}

pub fn grouped_mma_scratch_bytes(m: usize, num_experts: usize) -> usize {
    let max_tasks = num_experts + m.div_ceil(32);
    (num_experts + 2 + m + 2 * max_tasks + 16) * std::mem::size_of::<u32>()
}

/// Launch capture-safe Tensor Core grouped MoE GGUF GEMM (`gguf_grouped_plan`
/// + `gguf_grouped_mma_f16`).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_gguf_mma(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    debug_assert!(supports_gguf_grouped_mma(scheme_id, m, k, num_experts));
    let bm = 32u32;
    let nt = (n as u32).div_ceil(64).max(1);
    let max_tasks = (num_experts as u32) + (m as u32).div_ceil(bm);

    let x_f32_off = (x_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let idx_f32_off = (idx_byte_off / 4) as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let scratch_u32_off = (scratch_byte_off / 4) as u64;
    let (m_u, k_u, n_u, ne_u) = (m as u32, k as u32, n as u32, num_experts as u32);

    let plan_kernel = crate::kernels::gguf_grouped_plan_kernel(ctx);
    let plan_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut plan_launcher = stream.launch_builder(&plan_kernel.function);
    plan_launcher
        .arg(&mut *buffer)
        .arg(&idx_f32_off)
        .arg(&scratch_u32_off)
        .arg(&m_u)
        .arg(&ne_u)
        .arg(&bm);
    unsafe {
        plan_launcher
            .launch(plan_cfg)
            .expect("rlx-cuda: gguf_grouped_plan launch failed");
    }

    let mma_kernel = crate::kernels::gguf_grouped_mma_f16_kernel(ctx);
    let mma_cfg = LaunchConfig {
        grid_dim: (max_tasks * nt, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut mma_launcher = stream.launch_builder(&mma_kernel.function);
    mma_launcher
        .arg(&mut *buffer)
        .arg(&x_f32_off)
        .arg(&w_off_u64)
        .arg(&out_f32_off)
        .arg(&scratch_u32_off)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&ne_u)
        .arg(&scheme_id)
        .arg(&nt);
    unsafe {
        mma_launcher
            .launch(mma_cfg)
            .expect("rlx-cuda: gguf_grouped_mma_f16 launch failed");
    }
}

/// Scratch-free Tensor Core dense GGUF GEMM (`gguf_dense_mma_f16`) for `m >= 5`
/// on `NVFP4` (11), `Q8_0` (20), and `IQ4_XS` (7).
pub fn supports_gguf_dense_mma(scheme_id: u32, m: usize, k: usize) -> bool {
    !rlx_ir::env::flag("RLX_CUDA_GGUF_DENSE_MMA_DISABLE")
        && !rlx_ir::env::flag("RLX_CUDA_MATMUL_PRECISE")
        && !rlx_ir::env::flag("RLX_CUDA_PARITY")
        && !rlx_ir::env::flag("RLX_CUDA_NO_TF32")
        && m >= 5
        && match scheme_id {
            11 | 20 => k.is_multiple_of(128),
            7 => k.is_multiple_of(256),
            _ => false,
        }
}

/// Launch scratch-free Tensor Core dense GGUF GEMM (`gguf_dense_mma_f16`).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_mma(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    debug_assert!(supports_gguf_dense_mma(scheme_id, m, k));
    let kernel = crate::kernels::gguf_dense_mma_f16_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (
            (n as u32).div_ceil(64).max(1),
            (m as u32).div_ceil(64).max(1),
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let x_f32_off = (x_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let out_f32_off = (out_byte_off / 4) as u64;
    let (m_u, k_u, n_u) = (m as u32, k as u32, n as u32);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&x_f32_off)
        .arg(&w_off_u64)
        .arg(&out_f32_off)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: gguf_dense_mma_f16 launch failed");
    }
}

/// The element-strided GEMV for `m` (2–16) rows: each weight chunk decoded
/// once for every row, each row's output the `m == 1` kernel's.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gemv_rows(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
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
    debug_assert!(gguf_gemv_rows_supported(scheme_id, m, k));
    let (m_u, n_u, k_u) = (m as u64, n as u64, k as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let out_u = (out_byte_off / 4) as u64;
    let use_elem_fast = (matches!(scheme_id, 1 | 7 | 11 | 20 | 30 | 31)
        || gguf_gemv_elem_enabled())
        && !(scheme_id == 0
            && (rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_WARP")
                || rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_COOP")))
        && gguf_fast_gemv_enabled()
        && w_byte_off.is_multiple_of(4);
    if use_elem_fast {
        if scheme_id == 20 {
            if let Some(split_k) = q8_0_split_k_for(n, k, scratch_byte_off) {
                let scratch_u = (scratch_byte_off / 4) as u64;
                let k_split = crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_splitk_kernel(ctx);
                let cfg_split = LaunchConfig {
                    grid_dim: (n as u32, split_k, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l1 = stream.launch_builder(&k_split.function);
                l1.arg(&mut *buffer)
                    .arg(&m_u)
                    .arg(&n_u)
                    .arg(&k_u)
                    .arg(&x_u)
                    .arg(&w_u)
                    .arg(&scratch_u)
                    .arg(&split_k);
                unsafe {
                    l1.launch(cfg_split)
                        .expect("rlx-cuda: Q8_0 rows splitk launch failed");
                }
                let k_red = crate::kernels::dequant_matmul_gguf_splitk_reduce_kernel(ctx);
                let cfg_red = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l2 = stream.launch_builder(&k_red.function);
                l2.arg(&mut *buffer)
                    .arg(&m_u)
                    .arg(&n_u)
                    .arg(&scratch_u)
                    .arg(&out_u)
                    .arg(&split_k);
                unsafe {
                    l2.launch(cfg_red)
                        .expect("rlx-cuda: Q8_0 splitk reduce launch failed");
                }
                return;
            }
            if q8_0_col_cta_eligible(n, k) {
                let kernel = crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_col_kernel(ctx);
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launcher = stream.launch_builder(&kernel.function);
                launcher
                    .arg(&mut *buffer)
                    .arg(&m_u)
                    .arg(&n_u)
                    .arg(&k_u)
                    .arg(&x_u)
                    .arg(&w_u)
                    .arg(&out_u);
                unsafe {
                    launcher
                        .launch(cfg)
                        .expect("rlx-cuda: Q8_0 rows col-CTA launch failed");
                }
                return;
            }
        }
        if scheme_id == 2 && k == 256 && m <= 8 && x_byte_off.is_multiple_of(16) && n >= 16 {
            let kernel = crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_k256_kernel(ctx);
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(16), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launcher = stream.launch_builder(&kernel.function);
            launcher
                .arg(&mut *buffer)
                .arg(&m_u)
                .arg(&n_u)
                .arg(&k_u)
                .arg(&x_u)
                .arg(&w_u)
                .arg(&out_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: Q6_K k256 GEMV rows launch failed");
            }
            return;
        }
        if matches!(scheme_id, 2 | 20) && m <= 8 && k >= 256 && k.is_multiple_of(256) && n >= 16 {
            let tiled_kernel = if scheme_id == 2 {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q6_k_tiled_kernel(ctx)
            } else {
                crate::kernels::dequant_matmul_gguf_gemv_rows_q8_0_tiled_kernel(ctx)
            };
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(16), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launcher = stream.launch_builder(&tiled_kernel.function);
            launcher
                .arg(&mut *buffer)
                .arg(&m_u)
                .arg(&n_u)
                .arg(&k_u)
                .arg(&x_u)
                .arg(&w_u)
                .arg(&out_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: tiled GGUF few-row GEMV launch failed");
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
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(8), 1, 1),
                block_dim: (256u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launcher = stream.launch_builder(&kernel.function);
            launcher
                .arg(&mut *buffer)
                .arg(&m_u)
                .arg(&n_u)
                .arg(&k_u)
                .arg(&x_u)
                .arg(&w_u)
                .arg(&out_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: fast GGUF few-row GEMV launch failed");
            }
            return;
        }
    }
    let kernel = crate::kernels::dequant_matmul_gguf_gemv_rows_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&out_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_matmul_gguf_gemv_rows launch failed");
    }
}

/// The element-strided decode GEMV for Q4_K / Q6_K (Q8_0 always uses it):
/// on unless `RLX_GGUF_GEMV_ELEM=0`.
pub fn gguf_gemv_elem_enabled() -> bool {
    rlx_ir::env::var("RLX_GGUF_GEMV_ELEM").as_deref() != Some("0")
}

/// Launch fused GGUF GEMV (`m == 1`) — one thread per output column for
/// Q4_K/Q6_K; cooperative block-per-row for Q1_0 / Q2_0 / G8_0.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gemv_m1(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    debug_assert!(gguf_fused_gemv_m1_supported(scheme_id, 1, k));
    let x_off = x_byte_off / 4;
    let out_off = out_byte_off / 4;

    // Q1_0: one CTA per output row — threads split the k/128 weight blocks.
    // Cuts the serial-per-row decode that dominated Bonsai-27B tok/s.
    if scheme_id == 24 {
        let kernel = dequant_matmul_gguf_q1_gemv_kernel(ctx);
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q1_gemv launch failed");
        }
        return;
    }

    // Q2_0 / G8_0: same cooperative block-per-row shape as Q1_0. Being
    // scratch-free is the point as much as the speed — the alternative path
    // materializes the whole [n, k] weight as f32, and Pestle's 248320-row
    // lm_head is a 5.1 GiB slab that does not fit beside the packed weights
    // on a 16 GiB card.
    if scheme_id == 25 || scheme_id == 28 {
        let kernel = if scheme_id == 25 {
            dequant_matmul_gguf_q2_gemv_kernel(ctx)
        } else {
            dequant_matmul_gguf_g8_gemv_kernel(ctx)
        };
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: fused Q2_0/G8_0 GEMV launch failed");
        }
        return;
    }

    // Q4_K: OPT-IN warp-per-row GEMV (`RLX_CUDA_Q4K_GEMV_WARP=1`). One warp (32
    // lanes) per output row, lanes split each super-block's 256 elements — full
    // occupancy at small k (unlike the block-per-row `..._q4k_gemv` coop kernel,
    // which idles all but `k/256` lanes). 8 warps/block → block holds 8 rows.
    if scheme_id == 0 && rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_WARP") {
        let kernel = dequant_matmul_gguf_q4k_gemv_warp_kernel(ctx);
        let warps_per_block = 8u32;
        let block = warps_per_block * 32u32;
        let grid = (n as u32).div_ceil(warps_per_block);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q4k_gemv_warp launch failed");
        }
        return;
    }

    // Q4_K: OPT-IN cooperative block-per-row GEMV (`RLX_CUDA_Q4K_GEMV_COOP=1`).
    // Coalesced weight loads (contiguous super-blocks per row) + fused dequant
    // (no local slab) + Neumaier reduce — vs the default one-thread-per-row
    // scalar path whose 32 lanes each stride a whole row. Left opt-in because
    // (a) it's Neumaier-compensated so NOT bit-identical to the scalar path
    // (validated coherent only on LFM2.5-Q4_K so far — this kernel is shared by
    // every CUDA GGUF model), and (b) at small k (few super-blocks/row) the
    // coalescing win is modest. Enable once validated across more models.
    if scheme_id == 0 && rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_COOP") {
        let kernel = dequant_matmul_gguf_q4k_gemv_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (128u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q4k_gemv launch failed");
        }
        return;
    }

    // Q8_0 / Q4_K / Q5_K / Q6_K: one block per row, threads striding its elements
    // (all busy at any k). `RLX_GGUF_GEMV_ELEM=0` keeps the one-thread-per-row
    // scalar kernel for Q4_K / Q6_K.
    if matches!(scheme_id, 1 | 7 | 11 | 20 | 30 | 31) || gguf_gemv_elem_enabled() {
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        if gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) && scheme_id == 20 {
            if let Some(split_k) = q8_0_split_k_for(n, k, scratch_byte_off) {
                let m_u = 1u64;
                let scratch_u = (scratch_byte_off / 4) as u64;
                let k_split = crate::kernels::dequant_matmul_gguf_gemv_q8_0_splitk_kernel(ctx);
                let cfg_split = LaunchConfig {
                    grid_dim: (n as u32, split_k, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l1 = stream.launch_builder(&k_split.function);
                l1.arg(&mut *buffer)
                    .arg(&n_u)
                    .arg(&k_u)
                    .arg(&x_u)
                    .arg(&w_u)
                    .arg(&scratch_u)
                    .arg(&split_k);
                unsafe {
                    l1.launch(cfg_split)
                        .expect("rlx-cuda: Q8_0 m1 splitk launch failed");
                }
                let k_red = crate::kernels::dequant_matmul_gguf_splitk_reduce_kernel(ctx);
                let cfg_red = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l2 = stream.launch_builder(&k_red.function);
                l2.arg(&mut *buffer)
                    .arg(&m_u)
                    .arg(&n_u)
                    .arg(&scratch_u)
                    .arg(&out_u)
                    .arg(&split_k);
                unsafe {
                    l2.launch(cfg_red)
                        .expect("rlx-cuda: Q8_0 m1 splitk reduce launch failed");
                }
                return;
            }
            if q8_0_col_cta_eligible(n, k) {
                let kernel = crate::kernels::dequant_matmul_gguf_gemv_q8_0_col_kernel(ctx);
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launcher = stream.launch_builder(&kernel.function);
                launcher
                    .arg(&mut *buffer)
                    .arg(&n_u)
                    .arg(&k_u)
                    .arg(&x_u)
                    .arg(&w_u)
                    .arg(&out_u);
                unsafe {
                    launcher
                        .launch(cfg)
                        .expect("rlx-cuda: Q8_0 m1 col-CTA launch failed");
                }
                return;
            }
        }
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(8), 1, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let fast_kernel = if gguf_fast_gemv_enabled() && w_byte_off.is_multiple_of(4) {
            match scheme_id {
                20 => Some(crate::kernels::dequant_matmul_gguf_gemv_q8_0_kernel(ctx)),
                2 => Some(crate::kernels::dequant_matmul_gguf_gemv_q6_k_kernel(ctx)),
                0 => Some(crate::kernels::dequant_matmul_gguf_gemv_q4_k_kernel(ctx)),
                1 => Some(crate::kernels::dequant_matmul_gguf_gemv_q5_k_kernel(ctx)),
                7 => Some(crate::kernels::dequant_matmul_gguf_gemv_iq4_xs_kernel(ctx)),
                _ => None,
            }
        } else {
            None
        };
        if let Some(kernel) = fast_kernel {
            let mut launcher = stream.launch_builder(&kernel.function);
            launcher
                .arg(&mut *buffer)
                .arg(&n_u)
                .arg(&k_u)
                .arg(&x_u)
                .arg(&w_u)
                .arg(&out_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: fast GGUF GEMV launch failed");
            }
            return;
        }
        let kernel = crate::kernels::dequant_matmul_gguf_gemv_elem_kernel(ctx);
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u)
            .arg(&scheme_id);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_gemv_elem launch failed");
        }
        return;
    }

    let kernel = dequant_matmul_gguf_kernel(ctx);
    let (grid, block) = crate::kernels::dispatch_grid_1d(n as u32, 64);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };
    let x_off_u = x_off as u32;
    let out_off_u = out_off as u32;
    let w_off = w_byte_off as u32;
    let n_u = n as u32;
    let k_u = k as u32;
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&x_off_u)
        .arg(&w_off)
        .arg(&out_off_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_matmul_gguf launch failed");
    }
}

/// Launch `matmul_bt`: `C[m,n] = A[m,k] @ W[n,k]^T` with row-major arena offsets.
fn run_matmul_bt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    precise_default: bool,
) {
    let kernel = matmul_bt_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1),
        block_dim: (8, 8, 1),
        shared_mem_bytes: 0,
    };
    let m_u = m as u32;
    let k_u = k as u32;
    let n_u = n as u32;
    // 64-bit element offsets: the packed 27B arena is >4 GB, so a u32 offset
    // truncates and the sgemm reads/writes the wrong rows (garbage logits).
    // Kernel params are `unsigned long long` (see matmul_bt.cu).
    let a_off = (x_byte_off / 4) as u64;
    let b_off = (w_byte_off / 4) as u64;
    let c_off = (out_byte_off / 4) as u64;
    // Double-single (compensated) dot-product accumulation — see matmul_bt.cu.
    // On by default for strict-parity runs; opt-in elsewhere via
    // RLX_CUDA_MATMUL_PRECISE. Improves the k-reduction precision so a coarse
    // 1-bit (Q1_0) model's near-tie argmaxes track the reference.
    // Double-single (compensated) dot-product accumulation — see matmul_bt.cu.
    // Always on for Q1_0 (`precise_default`) unless RLX_CUDA_MATMUL_PRECISE=0.
    // Also via RLX_CUDA_PARITY / RLX_CUDA_NO_TF32. Improves near-tie argmaxes for 1-bit.
    let precise_off = matches!(
        rlx_ir::env::var("RLX_CUDA_MATMUL_PRECISE").as_deref(),
        Some("0") | Some("false") | Some("off")
    );
    let precise: u32 = if precise_off {
        0
    } else {
        (precise_default
            || rlx_ir::env::flag("RLX_CUDA_PARITY")
            || rlx_ir::env::flag("RLX_CUDA_NO_TF32")
            || rlx_ir::env::flag("RLX_CUDA_MATMUL_PRECISE")) as u32
    };

    // Opt-in Hopper TMA NT GEMM (`RLX_CUDA_TMA` on sm_90). Only when compensated
    // accumulation isn't requested (the TMA kernel does plain FMA) and the tile
    // is eligible; otherwise fall through to `matmul_bt`. Inert off sm_90.
    if precise == 0 && crate::backend::tma_arch(ctx).is_some() {
        let base = {
            let (p, _guard) = buffer.device_ptr(stream);
            p
        };
        if let Some((a_map, w_map)) = crate::backend::build_tma_nt_maps(
            base,
            m as u32,
            k as u32,
            n as u32,
            x_byte_off as u64,
            w_byte_off as u64,
        ) {
            let tma = matmul_bt_tma_kernel(ctx);
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let c_off_u = (out_byte_off / 4) as u64;
            // matmul_bt_tma(a_map, w_map, arena, M, K, N, c_off): the two
            // tensor-maps are the leading grid-constant args.
            let mut launcher = stream.launch_builder(&tma.function);
            launcher
                .arg(&a_map)
                .arg(&w_map)
                .arg(&mut *buffer)
                .arg(&m_u)
                .arg(&k_u)
                .arg(&n_u)
                .arg(&c_off_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: matmul_bt_tma launch failed");
            }
            return;
        }
    }

    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&a_off)
        .arg(&b_off)
        .arg(&c_off)
        .arg(&precise);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: matmul_bt launch failed");
    }
}

/// MxFp4x2 two-level residual E2M1 `DequantMatMul` on CUDA: decode the packed
/// `[plane0|plane1]` weight + `[s0|s1]` scales into f32 `[n,k]` scratch (the
/// `matmul_bt` row-major convention, via `mxfp4x2_dequant_nk`), then
/// `C = X @ Wᵀ`. Twin of `rlx_rocm::gguf_gpu::run_dequant_matmul_mxfp4x2_gpu`
/// (which uses hipBLAS sgemm(N,N) + the `[k,n]` `mxfp4x2_dequant` kernel).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_mxfp4x2_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let total = (k * n) as u32;
    let threads = 256u32.min(total).max(1);
    let grid = total.div_ceil(threads);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let kernel = crate::kernels::mxfp4x2_dequant_nk_kernel(ctx);
    let w_off_u64 = w_byte_off as u64;
    let s_f32_off = (scale_byte_off / 4) as u64;
    let dst_f32_off = (scratch_byte_off / 4) as u64;
    let (k_u, n_u, g_u) = (k as u32, n as u32, group as u32);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&w_off_u64)
        .arg(&s_f32_off)
        .arg(&dst_f32_off)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&g_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: mxfp4x2_dequant_nk launch failed");
    }

    run_matmul_bt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        x_byte_off,
        scratch_byte_off,
        out_byte_off,
        false,
    );
}

/// Shared `C[m,n] = X[m,k] @ W[n,k]^T` launcher: uses cuBLAS SGEMM (TF32 Tensor
/// Cores when enabled) for `m >= 32` when not in strict precision mode, falling
/// back to `matmul_bt` for small `m` or exact FP32 runs.
#[allow(clippy::too_many_arguments)]
fn launch_gemm_bt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    blas: Option<&Arc<Mutex<CudaBlas>>>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    precise: bool,
) {
    if !precise
        && m >= 32
        && !crate::runtime_config().no_cublas
        && let Some(blas) = blas
    {
        let blas = blas.lock().unwrap();
        let (arena_ptr, _guard) = buffer.device_ptr_mut(stream);
        let w_ptr = (arena_ptr + w_byte_off as u64) as *const f32;
        let x_ptr = (arena_ptr + x_byte_off as u64) as *const f32;
        let c_ptr = (arena_ptr + out_byte_off as u64) as *mut f32;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let result = unsafe {
            let _ = cudarc::cublas::result::set_stream(*blas.handle(), stream.cu_stream() as _);
            cudarc::cublas::result::sgemm(
                *blas.handle(),
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32,
                w_ptr,
                k as i32,
                x_ptr,
                k as i32,
                &beta as *const f32,
                c_ptr,
                n as i32,
            )
        };
        if result.is_ok() {
            return;
        }
    }
    run_matmul_bt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        precise,
    );
}

/// Launch `dequant_gguf` into arena scratch, then `C = X @ W^T` via cuBLAS / `matmul_bt`.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    blas: Option<&Arc<Mutex<CudaBlas>>>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    exact_f32: bool,
) {
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let total = k * n;
    let num_blocks = total / block_elems.max(1);
    if num_blocks == 0 {
        panic!(
            "rlx-cuda: dequant_gguf num_blocks=0 (m={m}, k={k}, n={n}, scheme_id={scheme_id}, block_elems={block_elems})"
        );
    }

    let kernel = dequant_gguf_kernel(ctx);
    let threads = 256u32.min(num_blocks as u32).max(1);
    let grid = num_blocks.div_ceil(threads as usize) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    // 64-bit arena offsets — see matmul_bt.cu / dequant_gguf.cu. The >4 GB
    // packed-27B arena overflows u32 → wrong weight slot → garbage.
    let dst_f32_off = (scratch_byte_off / 4) as u64;
    let w_off_u64 = w_byte_off as u64;
    let nb_u32 = num_blocks as u32;
    // Materialise the IQ grid LUT on this context once (cached). Bound
    // as a kernel arg unconditionally — non-IQ schemes ignore the pointer.
    let lut = crate::iq_grid::cuda_iq_grid_buffer(ctx, stream);
    use cudarc::driver::DevicePtr;
    let (lut_ptr, _lut_rec) = lut.device_ptr(stream);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&w_off_u64)
        .arg(&dst_f32_off)
        .arg(&scheme_id)
        .arg(&nb_u32)
        .arg(&lut_ptr);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_gguf launch failed");
    }

    // Scheme 24 = GgufQ1_0 — auto-enable compensated matmul by default.
    // Also auto-enable for large K, where the naive f32 k-reduction loses
    // several mantissa bits that the dequant just produced: opt in by setting
    // RLX_CUDA_MATMUL_PRECISE_MIN_K to the K above which compensation kicks in
    // for every GGUF scheme. Default unset ⇒ no perf change (compensation
    // stays opt-in for non-Q1_0 via RLX_CUDA_MATMUL_PRECISE / PARITY / NO_TF32,
    // which run_matmul_bt already honors regardless of `precise_default`).
    let precise_min_k =
        rlx_ir::env::var("RLX_CUDA_MATMUL_PRECISE_MIN_K").and_then(|v| v.parse::<usize>().ok());
    let precise_default = scheme_id == 24 || precise_min_k.is_some_and(|t| k >= t);
    let precise_off = matches!(
        rlx_ir::env::var("RLX_CUDA_MATMUL_PRECISE").as_deref(),
        Some("0") | Some("false") | Some("off")
    );
    launch_gemm_bt(
        ctx,
        stream,
        blas,
        buffer,
        m,
        k,
        n,
        x_byte_off,
        scratch_byte_off,
        out_byte_off,
        exact_f32 || (precise_default && !precise_off),
    );
}

/// GPU dequant + grouped matmul for MoE packed expert stacks.
///
/// Scratch layout at `scratch_byte_off` (f32 bytes):
///   `[0 .. k*n)`: dequantized expert slab
///   `[k*n .. k*n+m*k)`: sorted token inputs
///   `[k*n+m*k .. k*n+m*k+m*n)`: sorted outputs before unpermute
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_gguf_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    blas: Option<&Arc<Mutex<CudaBlas>>>,
    buffer: &mut CudaSlice<f32>,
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
    exact_f32: bool,
) {
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n);
    let num_blocks = (k * n) / scheme.gguf_block_size() as usize;

    stream
        .synchronize()
        .expect("rlx-cuda: grouped gguf pre-sync failed");

    let x_f32_off = x_byte_off / 4;
    let mut x_host = vec![0f32; m * k];
    stream
        .memcpy_dtoh(&buffer.slice(x_f32_off..x_f32_off + m * k), &mut x_host)
        .expect("rlx-cuda: grouped gguf x dtoh failed");

    let idx_f32_off = idx_byte_off / 4;
    let mut idx_host = vec![0f32; m];
    stream
        .memcpy_dtoh(&buffer.slice(idx_f32_off..idx_f32_off + m), &mut idx_host)
        .expect("rlx-cuda: grouped gguf idx dtoh failed");

    let (packed_in, original_pos, offsets) =
        rlx_cpu::gguf_matmul::grouped_moe_sort_plan(&x_host, &idx_host, m, k, num_experts);

    let dequant_off = scratch_byte_off;
    let pack_in_off = scratch_byte_off + k * n * 4;
    let pack_out_off = scratch_byte_off + (k * n + m * k) * 4;

    stream
        .memcpy_htod(
            &packed_in,
            &mut buffer.slice_mut(pack_in_off / 4..pack_in_off / 4 + m * k),
        )
        .expect("rlx-cuda: grouped gguf pack_in htod failed");

    let kernel = dequant_gguf_kernel(ctx);
    let block = 256u32.min(num_blocks as u32).max(1);
    let grid = num_blocks.div_ceil(block as usize) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };
    let dst_f32_off = (dequant_off / 4) as u64; // 64-bit: >4 GB arena (see dequant_gguf.cu)
    let nb_u32 = num_blocks as u32;

    let lut = crate::iq_grid::cuda_iq_grid_buffer(ctx, stream);
    use cudarc::driver::DevicePtr;
    let (lut_ptr, _lut_rec) = lut.device_ptr(stream);
    for e in 0..num_experts {
        let count = offsets[e + 1] - offsets[e];
        if count == 0 {
            continue;
        }
        let w_off = w_byte_off + e * slab_bytes;
        let w_off_u64 = w_off as u64; // 64-bit: >4 GB arena (see dequant_gguf.cu)
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&w_off_u64)
            .arg(&dst_f32_off)
            .arg(&scheme_id)
            .arg(&nb_u32)
            .arg(&lut_ptr);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: grouped dequant_gguf launch failed");
        }

        let in_start = offsets[e];
        launch_gemm_bt(
            ctx,
            stream,
            blas,
            buffer,
            count,
            k,
            n,
            pack_in_off + in_start * k * 4,
            dequant_off,
            pack_out_off + in_start * n * 4,
            exact_f32 || scheme_id == 24,
        );
    }

    let mut packed_out = vec![0f32; m * n];
    stream
        .memcpy_dtoh(
            &buffer.slice(pack_out_off / 4..pack_out_off / 4 + m * n),
            &mut packed_out,
        )
        .expect("rlx-cuda: grouped gguf pack_out dtoh failed");

    let mut out_host = vec![0f32; m * n];
    rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
        &packed_out,
        &original_pos,
        &mut out_host,
        m,
        n,
    );

    let out_f32_off = out_byte_off / 4;
    stream
        .memcpy_htod(
            &out_host,
            &mut buffer.slice_mut(out_f32_off..out_f32_off + m * n),
        )
        .expect("rlx-cuda: grouped gguf out htod failed");
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_swiglu_gguf_strided(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
pub fn run_dequant_grouped_swiglu_gguf_strided_dedup_opt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
pub fn run_dequant_grouped_swiglu_gguf_strided_dedup_pad(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let (m_u, n_u, k_u, ne_u) = (m as u64, n as u64, k as u64, num_experts as u64);
    let x_u = (x_byte_off / 4) as u64;
    let wg_u = w_gate_byte_off as u64;
    let wu_u = w_up_byte_off as u64;
    let idx_u = (idx_byte_off / 4) as u64;
    let out_u = (out_byte_off / 4) as u64;
    let x_div_u = x_row_div as u64;
    let idx_w_u = idx_width as u64;
    let idx_s_u = idx_row_stride as u64;
    if moe_dedup_enabled()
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
            launch_moe_dedup_bucket(
                ctx,
                stream,
                buffer,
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
        let kernel =
            crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_dedup_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(8), m as u32, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&ne_u)
            .arg(&x_u)
            .arg(&wg_u)
            .arg(&wu_u)
            .arg(&dedup_u)
            .arg(&out_u)
            .arg(&x_div_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: routed IQ4_XS SwiGLU dedup launch failed");
        }
        return true;
    }
    let kernel =
        crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_strided_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), m as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&ne_u)
        .arg(&x_u)
        .arg(&wg_u)
        .arg(&wu_u)
        .arg(&idx_u)
        .arg(&out_u)
        .arg(&x_div_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: routed IQ4_XS SwiGLU launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_moe_combine_gguf(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    if n == 0 || top_k == 0 {
        return;
    }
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
    let kernel = crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_combine_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(16), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&n_u)
        .arg(&ne_u)
        .arg(&tk_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&idx_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u)
        .arg(&probs_u)
        .arg(&shared_u)
        .arg(&sgate_u)
        .arg(&out_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: GGUF routed Q4_K k512 combine launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_swiglu_ride_q8_gguf(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
            launch_moe_dedup_bucket(
                ctx,
                stream,
                buffer,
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
        let kernel =
            crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_dedup_kernel(
                ctx,
            );
        let cfg = LaunchConfig {
            grid_dim: (grid_x, (m + 1) as u32, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&ne_u)
            .arg(&x_u)
            .arg(&wg_u)
            .arg(&wu_u)
            .arg(&dedup_u)
            .arg(&out_u)
            .arg(&x_div_u)
            .arg(&sh_n_u)
            .arg(&sh_wg_u)
            .arg(&sh_wu_u)
            .arg(&sh_out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: routed IQ4_XS SwiGLU ride Q8 dedup launch failed");
        }
        return true;
    }
    let kernel =
        crate::kernels::dequant_grouped_matmul_gguf_routed_iq4_xs_swiglu_ride_q8_strided_kernel(
            ctx,
        );
    let cfg = LaunchConfig {
        grid_dim: (grid_x, (m + 1) as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&ne_u)
        .arg(&x_u)
        .arg(&wg_u)
        .arg(&wu_u)
        .arg(&idx_u)
        .arg(&out_u)
        .arg(&x_div_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u)
        .arg(&sh_n_u)
        .arg(&sh_wg_u)
        .arg(&sh_wu_u)
        .arg(&sh_out_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: routed IQ4_XS SwiGLU ride Q8 strided launch failed");
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_moe_combine_ride_q8_gguf(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    if n == 0 || top_k == 0 {
        return;
    }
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
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(16), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&n_u)
        .arg(&ne_u)
        .arg(&tk_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&idx_u)
        .arg(&idx_w_u)
        .arg(&idx_s_u)
        .arg(&probs_u)
        .arg(&sh_x_u)
        .arg(&sh_w_u)
        .arg(&sgate_u)
        .arg(&out_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: GGUF routed Q4_K k512 combine ride Q8 launch failed");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_ride_q8_dedup_gguf(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
        launch_moe_dedup_bucket(
            ctx,
            stream,
            buffer,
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
    let kernel =
        crate::kernels::dequant_grouped_matmul_gguf_routed_q4_k_k512_ride_q8_dedup_kernel(ctx);
    let grid_x = (n.max(sh_n) as u32).div_ceil(8);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, (m + 1) as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&ne_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&dedup_u)
        .arg(&out_u)
        .arg(&x_div_u)
        .arg(&sh_n_u)
        .arg(&sh_x_u)
        .arg(&sh_w_u)
        .arg(&sh_out_u)
        .arg(&sh_m_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: routed Q4_K k512 ride Q8 dedup launch failed");
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_multi(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    if m == 0 {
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
        let cfg = LaunchConfig {
            grid_dim: (ns[0], 1, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n0)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w0)
            .arg(&w1)
            .arg(&o0);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: Q8_0 col SwiGLU launch failed");
        }
        return;
    }

    let total_n = ns[0] + ns[1] + ns[2];
    if scheme_id == 20 && total_n <= 512 && k.is_multiple_of(2048) {
        let silu_scale0 = f32::from_bits(silu_scale0_bits);
        let kernel = crate::kernels::dequant_matmul_gguf_q8_0_col_multi_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (total_n, 1, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&k_u)
            .arg(&n0)
            .arg(&n1)
            .arg(&n2)
            .arg(&x_u)
            .arg(&w0)
            .arg(&w1)
            .arg(&w2)
            .arg(&o0)
            .arg(&o1)
            .arg(&o2)
            .arg(&silu_scale0);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: Q8_0 col multi launch failed");
        }
        return;
    }

    let kernel = match scheme_id {
        20 => crate::kernels::dequant_matmul_gguf_q8_0_multi_kernel(ctx),
        1 if k.is_multiple_of(256) && m <= 8 => {
            crate::kernels::dequant_matmul_gguf_q5_k_multi_tiled_fast_kernel(ctx)
        }
        1 => crate::kernels::dequant_matmul_gguf_q5_k_multi_kernel(ctx),
        other => panic!("rlx-cuda: DequantMatmulGgufMulti unsupported scheme {other}"),
    };
    let cfg = LaunchConfig {
        grid_dim: (total_n.div_ceil(8), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n0)
        .arg(&n1)
        .arg(&n2)
        .arg(&x_u)
        .arg(&w0)
        .arg(&w1)
        .arg(&w2)
        .arg(&o0)
        .arg(&o1)
        .arg(&o2);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: GGUF multi launch failed");
    }
}

/// Fused quantized `k=256` HC-up projection + `qwen4_hc_mix_collapse` (`hc=4`, `m<=8`).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_hc_collapse(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    d: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    xn_off: u32,
    out_off: u32,
) {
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
        other => panic!("rlx-cuda: DequantMatmulGgufHcCollapse unsupported scheme {other}"),
    };
    let cfg = LaunchConfig {
        grid_dim: ((d as u32).div_ceil(8), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&d_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&xn_u)
        .arg(&out_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: GGUF HC collapse launch failed");
    }
}

pub fn lmhead_4bit_enabled() -> bool {
    rlx_ir::env::var("RLX_CUDA_4BIT_LM_HEAD").as_deref() != Some("0")
}

struct LmHeadQ4Cache {
    buf: CudaSlice<u8>,
    qs_byte_off: usize,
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
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    w_byte_off: usize,
    n: usize,
    k: usize,
) -> Option<Arc<LmHeadQ4Cache>> {
    let buffer_ptr_addr = {
        let (ptr, _guard) = buffer.device_ptr(stream);
        ptr as usize
    };
    let key = (buffer_ptr_addr, w_byte_off as u64);
    {
        let guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_ref()
            && let Some(entry) = map.get(&key)
        {
            return entry.clone();
        }
    }

    let scales_bytes = (n * (k / 64) * 2).next_multiple_of(16);
    let qs_bytes = n * (k / 8) * 4;
    let total_bytes = scales_bytes + qs_bytes;
    if let Err(msg) = crate::device::check_vram_fit(ctx, total_bytes as u64, 512 * 1024 * 1024) {
        eprintln!("[cuda-lmhead-q4] skipping 4-bit lm_head cache: {msg}");
        let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        map.insert(key, None);
        return None;
    }

    let Ok(buf) = stream.alloc_zeros::<u8>(total_bytes) else {
        let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        map.insert(key, None);
        return None;
    };

    let (scales_ptr, qs_ptr) = {
        let (base, _guard) = buf.device_ptr(stream);
        (base, base + scales_bytes as u64)
    };
    let w_u = w_byte_off as u64;
    let n_u = n as u64;
    let k_u = k as u64;
    let kernel = crate::kernels::dequant_q6_k_to_q4_64_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (n as u32, (k / 256) as u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&w_u)
        .arg(&scales_ptr)
        .arg(&qs_ptr)
        .arg(&n_u)
        .arg(&k_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_q6_k_to_q4_64 launch failed");
    }

    let entry = Arc::new(LmHeadQ4Cache {
        buf,
        qs_byte_off: scales_bytes,
    });
    let mut guard = LMHEAD_Q4_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    map.insert(key, Some(entry.clone()));
    Some(entry)
}

/// 4-bit Q4_64 candidate screen + exact Q6_K verify + argmax (`1 <= m <= 8`).
/// Falls back cleanly to exact Q6_K GEMV + argmax if physical VRAM guard declines cache allocation.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_lmhead_q4_screen_argmax(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    scores_byte_off: usize,
    scratch_byte_off: usize,
    out_off: u32,
) {
    if m == 0 || n == 0 {
        return;
    }
    if m > 8 {
        let mut r_base = 0usize;
        while r_base < m {
            let chunk = (m - r_base).min(8);
            run_dequant_lmhead_q4_screen_argmax(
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
        let outer = m as u32;
        let inner = n as u32;
        let in_off = (scores_byte_off / 4) as u32;
        let kernel = crate::kernels::argmax_block_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (outer, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&outer)
            .arg(&inner)
            .arg(&in_off)
            .arg(&out_off);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: lmhead fallback argmax_block launch failed");
        }
        return;
    };

    let q4_ptr = {
        let (p, _guard) = q4.buf.device_ptr(stream);
        p
    };
    let qs_off_u = q4.qs_byte_off as u64;
    let m_u = m as u64;
    let n_u = n as u64;
    let k_u = k as u64;
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let scores_u = (scores_byte_off / 4) as u64;

    const CAND_STRIDE: u64 = 512;
    const NUM_PARTS: u64 = 16;
    let cand_stride_u = CAND_STRIDE;
    let num_parts_u = NUM_PARTS;
    let cand_idx_u = (scratch_byte_off / 4) as u64;
    let part_val_u = cand_idx_u + m_u * CAND_STRIDE;
    let part_idx_u = part_val_u + m_u * NUM_PARTS;
    let out_u = out_off as u64;

    let smem_bytes = if m * k * 2 <= 32768 {
        (m * k * 2) as u32
    } else {
        (m * 256 * 2) as u32
    };

    {
        let k_screen = crate::kernels::dequant_matmul_gguf_lmhead_q4_64_screen_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(32), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };
        let mut l = stream.launch_builder(&k_screen.function);
        l.arg(&mut *buffer)
            .arg(&q4_ptr)
            .arg(&qs_off_u)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&scores_u);
        unsafe {
            l.launch(cfg)
                .expect("rlx-cuda: lmhead Q4_64 screen launch failed");
        }
    }
    {
        let k_pick = crate::kernels::dequant_matmul_gguf_lmhead_pick_top2_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (256, m as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = stream.launch_builder(&k_pick.function);
        l.arg(&mut *buffer)
            .arg(&n_u)
            .arg(&scores_u)
            .arg(&cand_idx_u)
            .arg(&cand_stride_u);
        unsafe {
            l.launch(cfg)
                .expect("rlx-cuda: lmhead top2 pick launch failed");
        }
    }
    {
        let k_verify = crate::kernels::dequant_matmul_gguf_lmhead_q6_k_verify_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (16, m as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = stream.launch_builder(&k_verify.function);
        l.arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&cand_idx_u)
            .arg(&cand_stride_u)
            .arg(&cand_stride_u)
            .arg(&part_val_u)
            .arg(&part_idx_u);
        unsafe {
            l.launch(cfg)
                .expect("rlx-cuda: lmhead Q6_K verify launch failed");
        }
    }
    {
        let k_final = crate::kernels::dequant_matmul_gguf_lmhead_final_argmax_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (m as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = stream.launch_builder(&k_final.function);
        l.arg(&mut *buffer)
            .arg(&m_u)
            .arg(&num_parts_u)
            .arg(&part_val_u)
            .arg(&part_idx_u)
            .arg(&out_u);
        unsafe {
            l.launch(cfg)
                .expect("rlx-cuda: lmhead final argmax launch failed");
        }
    }
}

#[cfg(test)]
mod wave4d7c_tests {
    use super::*;

    fn require_ctx() -> Option<Arc<CudaContext>> {
        match crate::device::cuda_context() {
            Some(ctx) => Some(ctx),
            None => {
                assert!(
                    !rlx_ir::env::flag("RLX_REQUIRE_DEVICE"),
                    "RLX_REQUIRE_DEVICE=1 set but no CUDA context"
                );
                None
            }
        }
    }

    fn htod_f32(stream: &Arc<CudaStream>, buf: &mut CudaSlice<f32>, off: usize, src: &[f32]) {
        let mut slot = buf.slice_mut(off..off + src.len());
        stream.memcpy_htod(src, &mut slot).expect("htod_f32");
    }

    fn htod_bytes(stream: &Arc<CudaStream>, buf: &mut CudaSlice<f32>, off: usize, src: &[u8]) {
        let words = src.len().div_ceil(4);
        let mut padded = vec![0u8; words * 4];
        padded[..src.len()].copy_from_slice(src);
        let f32s: Vec<f32> = padded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        htod_f32(stream, buf, off, &f32s);
    }

    fn htod_u32(stream: &Arc<CudaStream>, buf: &mut CudaSlice<f32>, off: usize, src: &[u32]) {
        let f32s: Vec<f32> = src.iter().map(|&v| f32::from_bits(v)).collect();
        htod_f32(stream, buf, off, &f32s);
    }

    fn dtoh_f32(
        stream: &Arc<CudaStream>,
        buf: &CudaSlice<f32>,
        off: usize,
        len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        let slot = buf.slice(off..off + len);
        stream.memcpy_dtoh(&slot, &mut out).expect("dtoh_f32");
        out
    }

    #[test]
    fn cuda_stack_limit_and_vram_fit_guard() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let mut limit = 0usize;
        let rc = unsafe {
            cudarc::driver::sys::cuCtxGetLimit(
                &mut limit,
                cudarc::driver::sys::CUlimit::CU_LIMIT_STACK_SIZE,
            )
        };
        assert_eq!(rc, cudarc::driver::sys::CUresult::CUDA_SUCCESS);
        assert!(
            limit <= crate::device::CUDA_STACK_LIMIT_BYTES,
            "stack limit {limit} > {}",
            crate::device::CUDA_STACK_LIMIT_BYTES
        );
        if let Some((free, total)) = crate::device::vram_free_total_bytes(&ctx) {
            assert!(total > 0 && free <= total);
            crate::device::check_vram_fit(&ctx, 1024 * 1024, 0)
                .expect("1 MiB check_vram_fit should succeed");
            let err =
                crate::device::check_vram_fit(&ctx, total.saturating_add(1024 * 1024 * 1024), 0);
            assert!(err.is_err(), "oversized check_vram_fit should reject");
        }
    }

    #[test]
    fn hc_collapse_q6_k_fast_matches_ref() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
        let d = 64usize;
        let w_words = (4 * d * 210) / 4;
        let mut w_u32 = vec![0u32; w_words];
        for b in 0..(4 * d) {
            let off_b = b * 210;
            let mut blk = [0u8; 210];
            for (i, byte) in blk[..208].iter_mut().enumerate() {
                *byte = ((b * 37 + i * 13 + 7) & 0xFF) as u8;
            }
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

            let mut buf = stream.alloc_zeros::<f32>(total_f32).expect("alloc");
            let x_host: Vec<f32> = (0..x_elems)
                .map(|i| ((i % 67) as f32 - 33.0) * 0.02)
                .collect();
            let xn_host: Vec<f32> = (0..xn_elems)
                .map(|i| ((i % 53) as f32 - 26.0) * 0.05)
                .collect();
            htod_f32(&stream, &mut buf, x_off, &x_host);
            htod_u32(&stream, &mut buf, w_off, &w_u32);
            htod_f32(&stream, &mut buf, xn_off, &xn_host);

            let m_u = m as u64;
            let d_u = d as u64;
            let x_u = x_off as u64;
            let w_u = (w_off * 4) as u64;
            let xn_u = xn_off as u64;
            let r_u = ref_off as u64;
            let cfg = LaunchConfig {
                grid_dim: (d.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let ref_k = crate::kernels::dequant_matmul_gguf_hc_collapse_q6_k_k256_kernel(&ctx);
            let mut l = stream.launch_builder(&ref_k.function);
            l.arg(&mut buf)
                .arg(&m_u)
                .arg(&d_u)
                .arg(&x_u)
                .arg(&w_u)
                .arg(&xn_u)
                .arg(&r_u);
            unsafe {
                l.launch(cfg).expect("ref launch");
            }
            run_dequant_matmul_gguf_hc_collapse(
                &ctx,
                &stream,
                &mut buf,
                m,
                d,
                2,
                x_off * 4,
                w_off * 4,
                xn_off as u32,
                fast_off as u32,
            );
            stream.synchronize().expect("sync");

            let r_h = dtoh_f32(&stream, &buf, ref_off, out_elems);
            let f_h = dtoh_f32(&stream, &buf, fast_off, out_elems);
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
    fn hc_combine_rms_norm_mix_q8_matches_separate() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
        let (hc, d, k, n0, n1) = (4usize, 2048usize, 8192usize, 256usize, 4usize);
        let row_bytes = (k / 32) * 34;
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

        let mut buf = stream.alloc_zeros::<f32>(total_f32).expect("alloc");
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
        let set_f16_scales = |words: &mut [u32], rows: usize| {
            let mut bytes = vec![0u8; words.len() * 4];
            for (i, &w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for r in 0..rows {
                for b in 0..(k / 32) {
                    let off = r * row_bytes + b * 34;
                    bytes[off] = 0x00;
                    bytes[off + 1] = 0x28;
                }
            }
            for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                words[i] = u32::from_le_bytes(*chunk);
            }
        };
        set_f16_scales(&mut w0_u32, n0);
        set_f16_scales(&mut w1_u32, n1);
        htod_f32(&stream, &mut buf, res_off, &res_h);
        htod_f32(&stream, &mut buf, y_off, &y_h);
        htod_f32(&stream, &mut buf, inj_off, &inj_h);
        htod_f32(&stream, &mut buf, gam_off, &gam_h);
        htod_u32(&stream, &mut buf, w0_off_f32, &w0_u32);
        htod_u32(&stream, &mut buf, w1_off_f32, &w1_u32);

        let inv_hc = 0.25f32;
        let eps = 1e-6f32;
        let silu_bits = inv_hc.to_bits();
        let res_u = res_off as u32;
        let y_u = y_off as u32;
        let inj_u = inj_off as u32;
        let gam_u = gam_off as u32;
        let c_ref_u = c_ref_off as u32;
        let n_ref_u = n_ref_off as u32;
        let s_u = 1u32;
        let hc_u = hc as u32;
        let d_u = d as u32;
        {
            let k_hc = crate::kernels::qwen4_hc_combine_rms_norm_kernel(&ctx);
            let cfg = LaunchConfig {
                grid_dim: (4, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = stream.launch_builder(&k_hc.function);
            l.arg(&mut buf)
                .arg(&res_u)
                .arg(&y_u)
                .arg(&inj_u)
                .arg(&gam_u)
                .arg(&c_ref_u)
                .arg(&n_ref_u)
                .arg(&s_u)
                .arg(&hc_u)
                .arg(&d_u)
                .arg(&inv_hc)
                .arg(&eps);
            unsafe {
                l.launch(cfg).expect("hc ref");
            }
        }
        run_dequant_matmul_gguf_multi(
            &ctx,
            &stream,
            &mut buf,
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
            &stream,
            &mut buf,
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
        stream.synchronize().expect("sync");
        for (ref_off, fus_off, len, label) in [
            (c_ref_off, c_fus_off, k, "combine_out"),
            (n_ref_off, n_fus_off, k, "norm_out"),
            (o0_ref_off, o0_fus_off, n0, "out0"),
            (o1_ref_off, o1_fus_off, n1, "out1"),
        ] {
            let r_h = dtoh_f32(&stream, &buf, ref_off, len);
            let f_h = dtoh_f32(&stream, &buf, fus_off, len);
            let md = r_h
                .iter()
                .zip(f_h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(md < 1e-4, "{label} max_diff={md}");
        }
    }

    #[test]
    fn lmhead_q4_64_screen_argmax_matches_exact_q6_k() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
        let (n, k) = (2048usize, 2048usize);
        let row_bytes = (k / 256) * 210;
        let w_words = (n * row_bytes).div_ceil(4);
        let mut w_raw = vec![0u8; w_words * 4];
        for j in 0..n {
            for sb in 0..(k / 256) {
                let b = &mut w_raw[(j * (k / 256) + sb) * 210..][..210];
                for (q, byte) in b[..128].iter_mut().enumerate() {
                    *byte = (((j * 7 + sb * 13 + q * 3) % 251) as u8) ^ 0x5A;
                }
                for (h, byte) in b[128..192].iter_mut().enumerate() {
                    *byte = ((j + sb + h * 5) % 256) as u8;
                }
                for (s, byte) in b[192..208].iter_mut().enumerate() {
                    let sv = (((j * 11 + s * 3) % 17) as i8) - 8;
                    *byte = sv as u8;
                }
                let d_bits: u16 = if j % 333 == 17 { 0x3800 } else { 0x2E00 };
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

            let mut buf = stream.alloc_zeros::<f32>(total).expect("alloc");
            let mut x_h = vec![0.0f32; x_elems];
            for r in 0..m {
                for kk in 0..k {
                    x_h[r * k + kk] = (((r * 19 + kk) % 29) as f32 - 14.0) * 0.04;
                }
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
            htod_f32(&stream, &mut buf, x_off, &x_h);
            htod_bytes(&stream, &mut buf, w_off, &w_raw);
            if m == 1 {
                run_dequant_matmul_gguf_gemv_m1(
                    &ctx,
                    &stream,
                    &mut buf,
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
                    &stream,
                    &mut buf,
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
            let outer = m as u32;
            let inner = n as u32;
            let rin = ref_scores_off as u32;
            let rout = ref_out_off as u32;
            {
                let k_arg = crate::kernels::argmax_block_kernel(&ctx);
                let cfg = LaunchConfig {
                    grid_dim: (outer, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&k_arg.function);
                l.arg(&mut buf).arg(&outer).arg(&inner).arg(&rin).arg(&rout);
                unsafe {
                    l.launch(cfg).expect("ref argmax");
                }
            }
            run_dequant_lmhead_q4_screen_argmax(
                &ctx,
                &stream,
                &mut buf,
                m,
                k,
                n,
                x_off * 4,
                w_off * 4,
                scores_off * 4,
                scratch_off * 4,
                out_off as u32,
            );
            stream.synchronize().expect("sync");
            let buf_addr = {
                let (p, _g) = buf.device_ptr(&stream);
                p as usize
            };
            remove_lmhead_q4_cache(buf_addr);

            let got = dtoh_f32(&stream, &buf, out_off, m);
            let want = dtoh_f32(&stream, &buf, ref_out_off, m);
            assert_eq!(got, want, "lmhead_q4_64_screen_argmax mismatch for m={m}");
        }
    }

    #[test]
    fn ride_mv_swiglu_down_and_combine_match_separate() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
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
            *v = (((i * 13) % 23) as f32 - 11.0) * 0.0002;
        }
        let mut idx_h = vec![0.0f32; m];
        let mut probs_h = vec![0.0f32; m];
        for r in 0..m {
            idx_h[r] = ((r * 3 + 1) % num_experts) as f32;
            probs_h[r] = 1.0 / (m as f32);
        }
        let sgate_h = vec![0.75f32];
        let mk_bytes = |sz: usize, blk_bytes: usize, hdr_bytes: usize, seed: usize| -> Vec<u8> {
            (0..sz)
                .map(|i| {
                    let in_blk = i % blk_bytes;
                    if in_blk < hdr_bytes {
                        [0x00, 0x2c][in_blk & 1]
                    } else {
                        ((i * 7 + seed) % 251) as u8
                    }
                })
                .collect()
        };
        let wg_r = mk_bytes(wg_r_bytes, 136, 2, 11);
        let wu_r = mk_bytes(wg_r_bytes, 136, 2, 29);
        let wd_r = mk_bytes(wd_r_bytes, 144, 4, 47);
        let sh_wg = mk_bytes(sh_gu_bytes, 34, 2, 61);
        let sh_wu = mk_bytes(sh_gu_bytes, 34, 2, 79);
        let sh_wd = mk_bytes(sh_dn_bytes, 34, 2, 97);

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
        off += wg_r.len().div_ceil(4) + 1;
        let wu_r_off = off;
        off += wu_r.len().div_ceil(4) + 1;
        let wd_r_off = off;
        off += wd_r.len().div_ceil(4) + 1;
        let sh_wg_off = off;
        off += sh_wg.len().div_ceil(4) + 1;
        let sh_wu_off = off;
        off += sh_wu.len().div_ceil(4) + 1;
        let sh_wd_off = off;
        off += sh_wd.len().div_ceil(4) + 1;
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
        let dm_ref_routed = off;
        off += m * n_down;
        let dm_ref_shared = off;
        off += n_down;
        let dm_got_routed = off;
        off += m * n_down;
        let dm_got_shared = off;
        off += n_down;
        let dedup_scratch_off = off;
        off += 16384;

        let mut buf = stream.alloc_zeros::<f32>(off).expect("alloc");
        htod_f32(&stream, &mut buf, x_off, &x_h);
        htod_f32(&stream, &mut buf, idx_off, &idx_h);
        htod_f32(&stream, &mut buf, probs_off, &probs_h);
        htod_f32(&stream, &mut buf, sgate_off, &sgate_h);
        htod_bytes(&stream, &mut buf, wg_r_off, &wg_r);
        htod_bytes(&stream, &mut buf, wu_r_off, &wu_r);
        htod_bytes(&stream, &mut buf, wd_r_off, &wd_r);
        htod_bytes(&stream, &mut buf, sh_wg_off, &sh_wg);
        htod_bytes(&stream, &mut buf, sh_wu_off, &sh_wu);
        htod_bytes(&stream, &mut buf, sh_wd_off, &sh_wd);

        // Separate SwiGLU + Shared + Combine path:
        run_dequant_grouped_swiglu_gguf_strided_dedup_opt(
            &ctx,
            &stream,
            &mut buf,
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
            &stream,
            &mut buf,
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
            &stream,
            &mut buf,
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
            &stream,
            &mut buf,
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

        // Ride-MV SwiGLU + Combine path:
        run_dequant_grouped_swiglu_ride_q8_gguf(
            &ctx,
            &stream,
            &mut buf,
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
            &stream,
            &mut buf,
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

        // Also test DequantGroupedMatmulRideQ8Gguf vs separate grouped+shared (Q4_K = scheme 0):
        run_dequant_grouped_matmul_gguf_routed_strided_dedup_opt(
            &ctx,
            &stream,
            &mut buf,
            m,
            k_down,
            n_down,
            num_experts,
            0,
            mid_ref * 4,
            wd_r_off * 4,
            idx_off * 4,
            0,
            dm_ref_routed * 4,
            1,
            top_k,
            top_k,
            false,
        );
        run_dequant_matmul_gguf_gemv_m1(
            &ctx,
            &stream,
            &mut buf,
            n_down,
            k_down,
            20,
            sh_mid_ref * 4,
            sh_wd_off * 4,
            0,
            dm_ref_shared * 4,
        );
        run_dequant_grouped_matmul_ride_q8_dedup_gguf(
            &ctx,
            &stream,
            &mut buf,
            m,
            k_down,
            n_down,
            num_experts,
            mid_got * 4,
            wd_r_off * 4,
            idx_off * 4,
            dedup_scratch_off * 4,
            dm_got_routed * 4,
            1,
            top_k,
            top_k,
            m_tok,
            n_down,
            sh_mid_got * 4,
            sh_wd_off * 4,
            dm_got_shared * 4,
            0,
            false,
        );
        stream.synchronize().expect("sync");

        let mid_r = dtoh_f32(&stream, &buf, mid_ref, m * n_up);
        let mid_g = dtoh_f32(&stream, &buf, mid_got, m * n_up);
        let mid_err = mid_r
            .iter()
            .zip(&mid_g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mid_err < 1e-4, "ride_mv swiglu mid_err={mid_err}");

        let ref_v = dtoh_f32(&stream, &buf, out_ref, n_down);
        let got_v = dtoh_f32(&stream, &buf, out_got, n_down);
        let max_err = ref_v
            .iter()
            .zip(&got_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "ride_mv combine max_err={max_err}");

        let dm_r_ref = dtoh_f32(&stream, &buf, dm_ref_routed, m * n_down);
        let dm_r_got = dtoh_f32(&stream, &buf, dm_got_routed, m * n_down);
        let dm_s_ref = dtoh_f32(&stream, &buf, dm_ref_shared, n_down);
        let dm_s_got = dtoh_f32(&stream, &buf, dm_got_shared, n_down);
        let r_rel = dm_r_ref
            .iter()
            .zip(&dm_r_got)
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
            .fold(0.0f32, f32::max);
        let s_err = dm_s_ref
            .iter()
            .zip(&dm_s_got)
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            r_rel < 2e-4,
            "ride_mv grouped matmul routed max_rel={r_rel}"
        );
        assert!(
            s_err < 2e-4,
            "ride_mv grouped matmul shared max_rel={s_err}"
        );
    }

    #[test]
    fn qwen4_gdn_lazy_fused3_matches_ring_prep_plus_lazy() {
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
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

            let mut buf = stream.alloc_zeros::<f32>(total).expect("alloc");
            htod_f32(&stream, &mut buf, x_off, &x_h);
            htod_f32(&stream, &mut buf, cring_sep, &conv_ring_h);
            htod_f32(&stream, &mut buf, cring_fus, &conv_ring_h);
            htod_f32(&stream, &mut buf, w_off, &w_h);
            htod_f32(&stream, &mut buf, ctrl_off, &ctrl_h);
            htod_f32(&stream, &mut buf, alpha_off, &a_h);
            htod_f32(&stream, &mut buf, beta_off, &b_h);
            htod_f32(&stream, &mut buf, ssm_a_off, &ssm_h);
            htod_f32(&stream, &mut buf, dt_off, &dt_h);
            htod_f32(&stream, &mut buf, pad_off, &pad_h);
            htod_f32(&stream, &mut buf, st_sep, &state_h);
            htod_f32(&stream, &mut buf, st_fus, &state_h);
            htod_f32(&stream, &mut buf, gring_sep, &gdn_ring_h);
            htod_f32(&stream, &mut buf, gring_fus, &gdn_ring_h);

            let eps = 1e-6f32;
            let (xu, crsu, wu, ctu, cou, au, bu, ssmu, dtu, pu, pou) = (
                x_off as u32,
                cring_sep as u32,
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
            {
                let k_prep = crate::kernels::qwen4_carried_conv1d_ring_gdn_prep_kernel(&ctx);
                let cfg = LaunchConfig {
                    grid_dim: ((2 * nk + nv + 1) as u32, s as u32, 1),
                    block_dim: (state as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&k_prep.function);
                l.arg(&mut buf)
                    .arg(&xu)
                    .arg(&crsu)
                    .arg(&wu)
                    .arg(&ctu)
                    .arg(&cou)
                    .arg(&au)
                    .arg(&bu)
                    .arg(&ssmu)
                    .arg(&dtu)
                    .arg(&pu)
                    .arg(&pou)
                    .arg(&seq_u)
                    .arg(&nku)
                    .arg(&nvu)
                    .arg(&stu_d)
                    .arg(&ch_u)
                    .arg(&ku)
                    .arg(&csl_u)
                    .arg(&hp1)
                    .arg(&eps);
                unsafe {
                    l.launch(cfg).expect("prep");
                }
            }
            {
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
                let k_lazy = crate::kernels::gated_delta_net_lazy_strided_kernel(&ctx);
                let cfg = LaunchConfig {
                    grid_dim: ((4 * nv) as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&k_lazy.function);
                l.arg(&mut buf)
                    .arg(&q64)
                    .arg(&k64)
                    .arg(&v64)
                    .arg(&g64)
                    .arg(&b64)
                    .arg(&st_sep64)
                    .arg(&rg_sep64)
                    .arg(&ct64)
                    .arg(&ds_sep64)
                    .arg(&batch_u)
                    .arg(&seq_u)
                    .arg(&nvu)
                    .arg(&stu_d)
                    .arg(&gpc_u)
                    .arg(&ch_u)
                    .arg(&rsl_u);
                unsafe {
                    l.launch(cfg).expect("lazy");
                }
            }
            {
                let (
                    x64,
                    crf64,
                    w64,
                    ct64,
                    a64,
                    be64,
                    sa64,
                    dt64,
                    pd64,
                    st_fus64,
                    rg_fus64,
                    ds_fus64,
                ) = (
                    x_off as u64,
                    cring_fus as u64,
                    w_off as u64,
                    ctrl_off as u64,
                    alpha_off as u64,
                    beta_off as u64,
                    ssm_a_off as u64,
                    dt_off as u64,
                    pad_off as u64,
                    st_fus as u64,
                    gring_fus as u64,
                    dst_fus as u64,
                );
                let k_fus = crate::kernels::qwen4_gdn_lazy_fused3_kernel(&ctx);
                let cfg = LaunchConfig {
                    grid_dim: ((nv as u32) * tiles_per_head, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&k_fus.function);
                l.arg(&mut buf)
                    .arg(&x64)
                    .arg(&crf64)
                    .arg(&w64)
                    .arg(&ct64)
                    .arg(&a64)
                    .arg(&be64)
                    .arg(&sa64)
                    .arg(&dt64)
                    .arg(&pd64)
                    .arg(&st_fus64)
                    .arg(&rg_fus64)
                    .arg(&ds_fus64)
                    .arg(&seq_u)
                    .arg(&nku)
                    .arg(&nvu)
                    .arg(&csl_u)
                    .arg(&rsl_u)
                    .arg(&hp1)
                    .arg(&eps);
                unsafe {
                    l.launch(cfg).expect("fused3");
                }
            }
            stream.synchronize().expect("sync");

            let ds = dtoh_f32(&stream, &buf, dst_sep, 6 * hs_n);
            let df = dtoh_f32(&stream, &buf, dst_fus, 6 * hs_n);
            let d_err = ds
                .iter()
                .zip(&df)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ss = dtoh_f32(&stream, &buf, st_sep, state_elems);
            let sf = dtoh_f32(&stream, &buf, st_fus, state_elems);
            let s_err = ss
                .iter()
                .zip(&sf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let crs = dtoh_f32(&stream, &buf, cring_sep, conv_ring_h.len());
            let crf = dtoh_f32(&stream, &buf, cring_fus, conv_ring_h.len());
            let cr_err = crs
                .iter()
                .zip(&crf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let grs = dtoh_f32(&stream, &buf, gring_sep + 10 * ring_stride, 6 * ring_stride);
            let grf = dtoh_f32(&stream, &buf, gring_fus + 10 * ring_stride, 6 * ring_stride);
            let gr_err = grs
                .iter()
                .zip(&grf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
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
        let Some(ctx) = require_ctx() else {
            return;
        };
        let stream = ctx.default_stream();
        let (batch, block, past, nh, nkv, dh, split_k) =
            (1usize, 8usize, 24usize, 16usize, 4usize, 64usize, 4usize);
        let q_len = batch * block * nh * dh;
        let pk_len = batch * past * nkv * dh;
        let bk_len = batch * block * nkv * dh;
        let mask_len = batch * (past + block);
        let out_len = q_len;

        let q_h: Vec<f32> = (0..q_len)
            .map(|i| ((i % 47) as f32 - 23.0) * 0.04)
            .collect();
        let pk_h: Vec<f32> = (0..pk_len)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.03)
            .collect();
        let pv_h: Vec<f32> = (0..pk_len)
            .map(|i| ((i % 61) as f32 - 30.0) * 0.03)
            .collect();
        let bk_h: Vec<f32> = (0..bk_len)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.04)
            .collect();
        let bv_h: Vec<f32> = (0..bk_len)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.04)
            .collect();
        // DFlash attention uses a [batch, past + block] binary padding mask (>0.5 active, <=0.5 pad).
        let mask_h: Vec<f32> = (0..mask_len)
            .map(|i| {
                if i % (past + block) < past + block - 2 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();

        // CPU reference (non-causal over active mask entries):
        let scale = 1.0f32 / (dh as f32).sqrt();
        let kv_grp = nh / nkv;
        let mut ref_out = vec![0.0f32; out_len];
        let tot_k = past + block;
        for b in 0..batch {
            for qr in 0..block {
                for h in 0..nh {
                    let kvh = h / kv_grp;
                    let mut scores = vec![f32::NEG_INFINITY; tot_k];
                    let mut m_max = f32::NEG_INFINITY;
                    let q_base = ((b * block + qr) * nh + h) * dh;
                    for kc in 0..tot_k {
                        if mask_h[b * tot_k + kc] <= 0.5 {
                            continue;
                        }
                        let mut dot = 0.0f32;
                        if kc < past {
                            let k_base = ((b * past + kc) * nkv + kvh) * dh;
                            for d in 0..dh {
                                dot += q_h[q_base + d] * pk_h[k_base + d];
                            }
                        } else {
                            let bc = kc - past;
                            let k_base = ((b * block + bc) * nkv + kvh) * dh;
                            for d in 0..dh {
                                dot += q_h[q_base + d] * bk_h[k_base + d];
                            }
                        }
                        let s = dot * scale;
                        scores[kc] = s;
                        if s > m_max {
                            m_max = s;
                        }
                    }
                    let mut weights = vec![0.0f32; tot_k];
                    let mut sum_w = 0.0f32;
                    for kc in 0..tot_k {
                        if mask_h[b * tot_k + kc] <= 0.5 {
                            continue;
                        }
                        let e = (scores[kc] - m_max).exp();
                        weights[kc] = e;
                        sum_w += e;
                    }
                    for kc in 0..tot_k {
                        if mask_h[b * tot_k + kc] <= 0.5 {
                            continue;
                        }
                        let w = weights[kc] / sum_w;
                        if kc < past {
                            let v_base = ((b * past + kc) * nkv + kvh) * dh;
                            for d in 0..dh {
                                ref_out[q_base + d] += w * pv_h[v_base + d];
                            }
                        } else {
                            let bc = kc - past;
                            let v_base = ((b * block + bc) * nkv + kvh) * dh;
                            for d in 0..dh {
                                ref_out[q_base + d] += w * bv_h[v_base + d];
                            }
                        }
                    }
                }
            }
        }

        let mut off = 0usize;
        let q_off = off;
        off += q_len;
        let pk_off = off;
        off += pk_len;
        let pv_off = off;
        off += pk_len;
        let bk_off = off;
        off += bk_len;
        let bv_off = off;
        off += bk_len;
        let mask_off = off;
        off += mask_len;
        let out_off = off;
        off += out_len;
        let mut buf = stream.alloc_zeros::<f32>(off).expect("alloc");
        htod_f32(&stream, &mut buf, q_off, &q_h);
        htod_f32(&stream, &mut buf, pk_off, &pk_h);
        htod_f32(&stream, &mut buf, pv_off, &pv_h);
        htod_f32(&stream, &mut buf, bk_off, &bk_h);
        htod_f32(&stream, &mut buf, bv_off, &bv_h);
        htod_f32(&stream, &mut buf, mask_off, &mask_h);

        let rows = (batch * block * nh) as u32;
        let scratch_bytes =
            crate::fused_ops_hook::gqa_native_splitk_scratch_bytes(rows as usize, dh, split_k)
                .expect("splitk scratch bytes");
        let scratch_buf = stream
            .alloc_zeros::<f32>(scratch_bytes / 4)
            .expect("scratch");
        let scratch_ptr = {
            let (p, _g) = scratch_buf.device_ptr(&stream);
            p
        };
        let waves = 256u32 / 32u32;
        let smem_bytes = (waves * dh as u32 + 2 * waves) * 4;
        {
            let k_split = crate::kernels::dflash_gqa_attn_splitk_kernel(&ctx);
            let cfg = LaunchConfig {
                grid_dim: (rows, split_k as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem_bytes,
            };
            let (bu, blku, pu, nhu, nkvu, dhu, sku) = (
                batch as u32,
                block as u32,
                past as u32,
                nh as u32,
                nkv as u32,
                dh as u32,
                split_k as u32,
            );
            let (qu, pku, pvu, bku, bvu, mu) = (
                q_off as u32,
                pk_off as u32,
                pv_off as u32,
                bk_off as u32,
                bv_off as u32,
                mask_off as u32,
            );
            let mut l = stream.launch_builder(&k_split.function);
            l.arg(&mut buf)
                .arg(&scratch_ptr)
                .arg(&bu)
                .arg(&blku)
                .arg(&pu)
                .arg(&nhu)
                .arg(&nkvu)
                .arg(&dhu)
                .arg(&sku)
                .arg(&qu)
                .arg(&pku)
                .arg(&pvu)
                .arg(&bku)
                .arg(&bvu)
                .arg(&mu);
            unsafe {
                l.launch(cfg).expect("splitk launch");
            }
        }
        {
            let k_comb = crate::kernels::dflash_gqa_attn_combine_kernel(&ctx);
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dhu, sku, ou) = (dh as u32, split_k as u32, out_off as u32);
            let mut l = stream.launch_builder(&k_comb.function);
            l.arg(&mut buf)
                .arg(&scratch_ptr)
                .arg(&rows)
                .arg(&dhu)
                .arg(&sku)
                .arg(&ou);
            unsafe {
                l.launch(cfg).expect("combine launch");
            }
        }
        stream.synchronize().expect("sync");
        let got = dtoh_f32(&stream, &buf, out_off, out_len);
        let max_err = ref_out
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "dflash_gqa_attn_splitk max_err={max_err}");
    }
}
