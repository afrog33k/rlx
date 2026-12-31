// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-userspace 2-rank P2P-BAR and Pull Zero-CU SDMA AllReduce for ROCm (`gfx1201` / `gfx1151`).
//!
//! Opt-in via `RLX_ROCM_P2P_AR=off|exact|fused|wht6|exact_sdma|wht6_sdma` (default `off`).
//! - `exact|fused|wht6` (Wave 2A): peer-mapped fine-grained/uncached staging + system-scope
//!   release/acquire atomics with a monotonic generation counter.
//! - `exact_sdma|wht6_sdma` (Wave 3A): dedicated non-blocking `ar_stream` per rank pulling the
//!   peer's local VRAM buffer via `hipMemcpyPeerAsync` into local `peer_rx` VRAM, synchronized
//!   strictly via `hipEventRecord` / `hipStreamWaitEvent` (zero CU polling / zero PCIe BAR reads).

use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::hip::{
    HIP_DEVICE_MALLOC_FINEGRAINED, HIP_DEVICE_MALLOC_UNCACHED, HIP_EVENT_DISABLE_TIMING,
    HIP_STREAM_NON_BLOCKING, HipDeviceptr, HipEvent, HipIpcMemHandle, HipKernel, HipRuntime,
    HipStream,
};

pub const P2P_AR_BLOCK: u32 = 256;
pub const P2P_AR_MAX_WGS: u32 = 64;
pub const P2P_SDMA_LOCAL_MAX_WGS: u32 = 1024;
pub const P2P_SDMA_SLOTS: usize = 4;
pub const DEFAULT_SLOT_BYTES: usize = 16 * 1024 * 1024;

const BOOTSTRAP_MAGIC: [u8; 8] = *b"RLXP2P01";

static P2P_CALLS: AtomicU64 = AtomicU64::new(0);

/// Number of P2P AllReduce kernel launches issued in this process.
pub fn calls() -> u64 {
    P2P_CALLS.load(Ordering::Relaxed)
}

/// Active mode selected by `RLX_ROCM_P2P_AR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum P2pArMode {
    #[default]
    Off,
    Exact,
    Fused,
    Wht6,
    ExactSdma,
    Wht6Sdma,
}

impl P2pArMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let v = raw.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "off" | "0" | "false" | "no" => Ok(Self::Off),
            "exact" | "1" => Ok(Self::Exact),
            "fused" => Ok(Self::Fused),
            "wht6" => Ok(Self::Wht6),
            "exact_sdma" => Ok(Self::ExactSdma),
            "wht6_sdma" => Ok(Self::Wht6Sdma),
            _ => Err(format!(
                "unknown RLX_ROCM_P2P_AR={raw:?} (expected off|exact|fused|wht6|exact_sdma|wht6_sdma)"
            )),
        }
    }

    pub fn from_env() -> Self {
        match rlx_ir::env::var("RLX_ROCM_P2P_AR") {
            None => Self::Off,
            Some(v) => Self::parse(&v).unwrap_or_else(|msg| {
                eprintln!("rlx-rocm: {msg} — defaulting to off");
                Self::Off
            }),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Exact => "exact",
            Self::Fused => "fused",
            Self::Wht6 => "wht6",
            Self::ExactSdma => "exact_sdma",
            Self::Wht6Sdma => "wht6_sdma",
        }
    }

    /// Modes supported by `P2pRankEndpoint` in multi-process IPC collective bootstrap.
    pub fn is_ipc_all_reduce_supported(self) -> bool {
        matches!(self, Self::Exact | Self::Wht6)
    }
}

/// Variant selector for two-phase Pull Zero-CU SDMA AllReduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdmaArVariant {
    ExactF32,
    ExactBf16,
    Wht6F32,
}

impl SdmaArVariant {
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::ExactBf16 => 2,
            Self::ExactF32 | Self::Wht6F32 => 4,
        }
    }
}

/// Partition `rows` contiguously into at most `num_slices` `(row_start, row_count)` slices.
pub fn partition_rows(rows: usize, num_slices: usize) -> Vec<(usize, usize)> {
    if rows == 0 || num_slices == 0 {
        return Vec::new();
    }
    let s = num_slices.min(rows);
    let base = rows / s;
    let rem = rows % s;
    let mut out = Vec::with_capacity(s);
    let mut start = 0usize;
    for i in 0..s {
        let count = base + usize::from(i < rem);
        out.push((start, count));
        start += count;
    }
    out
}

/// Minimum staging bytes per slot required by `wht6` for `n` FP32 elements.
#[inline]
pub fn wht6_slot_bytes(n: usize) -> usize {
    let blocks = n.div_ceil(32);
    let scales_bytes = (blocks * 2 + 3) & !3;
    scales_bytes + blocks * 24
}

/// Compiled 2-rank P2P kernel set loaded on a single HIP device.
pub struct P2pKernels {
    pub oneshot_f32: HipKernel,
    pub oneshot_bf16: HipKernel,
    pub fused_ar_res_rmsnorm_f32: HipKernel,
    pub oneshot_wht6_f32: HipKernel,
    pub wht6_pack_local_f32: HipKernel,
    pub wht6_unpack_add_local_f32: HipKernel,
    pub exact_add_local_f32: HipKernel,
    pub exact_add_local_bf16: HipKernel,
}

impl P2pKernels {
    pub fn compile_for_device(rt: &Arc<HipRuntime>, device: i32) -> Result<Self, String> {
        rt.set_device(device)
            .map_err(|e| format!("hipSetDevice({device}): {e}"))?;
        let arch = rt
            .device_gcn_arch_name()
            .or_else(crate::hip::rocm_target_arch);
        let src = rlx_gpu_kernels::rocm::ROCM_P2P_ALLREDUCE_CU;
        let hsaco = rt
            .hiprtc_compile_to_hsaco_for(src, "rocm_p2p_allreduce", arch.as_deref())
            .map_err(|e| format!("hipRTC rocm_p2p_allreduce (dev {device}): {e}"))?;

        let load = |entry: &str| -> Result<HipKernel, String> {
            let k = HipKernel::from_hsaco(rt, &hsaco, entry)
                .map_err(|e| format!("hipModuleGetFunction({entry}, dev {device}): {e}"))?;
            Ok(k.with_expected_params(rlx_gpu_kernels::declared_param_count(src, entry)))
        };

        Ok(Self {
            oneshot_f32: load("rocm_p2p_oneshot_2rank_f32")?,
            oneshot_bf16: load("rocm_p2p_oneshot_2rank_bf16")?,
            fused_ar_res_rmsnorm_f32: load("rocm_p2p_ar_res_rmsnorm_2rank_f32")?,
            oneshot_wht6_f32: load("rocm_p2p_oneshot_2rank_wht6_f32")?,
            wht6_pack_local_f32: load("rocm_p2p_wht6_pack_local_f32")?,
            wht6_unpack_add_local_f32: load("rocm_p2p_wht6_unpack_add_local_f32")?,
            exact_add_local_f32: load("rocm_p2p_exact_add_local_f32")?,
            exact_add_local_bf16: load("rocm_p2p_exact_add_local_bf16")?,
        })
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn launch_wht6_pack_local_f32(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        local_tx: HipDeviceptr,
        n: u32,
    ) -> Result<(), String> {
        let blocks = n.div_ceil(32);
        let grid_x = blocks.div_ceil(8).clamp(1, P2P_SDMA_LOCAL_MAX_WGS);
        let mut a_x = x_local;
        let mut a_tx = local_tx;
        let mut a_n = n;
        let mut params: [*mut std::ffi::c_void; 3] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_tx as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
        ];
        unsafe {
            self.wht6_pack_local_f32
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_wht6_pack_local_f32: {e}"))
        }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn launch_wht6_unpack_add_local_f32(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        peer_rx: HipDeviceptr,
        out: HipDeviceptr,
        n: u32,
    ) -> Result<(), String> {
        let blocks = n.div_ceil(32);
        let grid_x = blocks.div_ceil(8).clamp(1, P2P_SDMA_LOCAL_MAX_WGS);
        let mut a_x = x_local;
        let mut a_rx = peer_rx;
        let mut a_out = out;
        let mut a_n = n;
        let mut params: [*mut std::ffi::c_void; 4] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_rx as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
        ];
        unsafe {
            self.wht6_unpack_add_local_f32
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_wht6_unpack_add_local_f32: {e}"))
        }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn launch_exact_add_local(
        &self,
        bf16: bool,
        stream: HipStream,
        x_local: HipDeviceptr,
        peer_rx: HipDeviceptr,
        out: HipDeviceptr,
        n: u32,
    ) -> Result<(), String> {
        let elems_per_wg = if bf16 {
            P2P_AR_BLOCK * 8
        } else {
            P2P_AR_BLOCK * 4
        };
        let grid_x = n.div_ceil(elems_per_wg).clamp(1, P2P_SDMA_LOCAL_MAX_WGS);
        let mut a_x = x_local;
        let mut a_rx = peer_rx;
        let mut a_out = out;
        let mut a_n = n;
        let mut params: [*mut std::ffi::c_void; 4] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_rx as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
        ];
        let (kernel, name) = if bf16 {
            (&self.exact_add_local_bf16, "rocm_p2p_exact_add_local_bf16")
        } else {
            (&self.exact_add_local_f32, "rocm_p2p_exact_add_local_f32")
        };
        unsafe {
            kernel
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("{name}: {e}"))
        }
    }
}

/// One rank's view of a 2-rank P2P AllReduce channel.
pub struct P2pRankEndpoint {
    rt: Arc<HipRuntime>,
    rank: usize,
    device: i32,
    owned_ptrs: Vec<HipDeviceptr>,
    ipc_opened_ptr: Option<HipDeviceptr>,
    local_stage: HipDeviceptr,
    peer_stage: HipDeviceptr,
    local_flags: HipDeviceptr,
    peer_flags: HipDeviceptr,
    slot_bytes: usize,
    launch_mu: Mutex<u32>,
    kernels: P2pKernels,
}

unsafe impl Send for P2pRankEndpoint {}
unsafe impl Sync for P2pRankEndpoint {}

struct DeviceBufGuard<'a> {
    rt: &'a HipRuntime,
    device: i32,
    ptr: HipDeviceptr,
}

impl<'a> DeviceBufGuard<'a> {
    fn new(rt: &'a HipRuntime, device: i32, ptr: HipDeviceptr) -> Self {
        Self { rt, device, ptr }
    }

    fn disarm(mut self) -> HipDeviceptr {
        let p = self.ptr;
        self.ptr = 0;
        p
    }
}

impl Drop for DeviceBufGuard<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.rt.set_device(self.device);
            unsafe {
                let _ = (self.rt.hip_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

fn align_slot_bytes(slot_bytes: usize) -> Result<usize, String> {
    let aligned = slot_bytes.max(4096).next_multiple_of(16);
    u32::try_from(aligned)
        .map(|v| v as usize)
        .map_err(|_| format!("p2p_ar slot_bytes {aligned} exceeds u32::MAX"))
}

impl Drop for P2pRankEndpoint {
    fn drop(&mut self) {
        let _ = self.rt.set_device(self.device);
        if let Some(p) = self.ipc_opened_ptr.take() {
            let _ = self.rt.ipc_close_mem_handle(p);
        }
        for p in self.owned_ptrs.drain(..) {
            if p != 0 {
                unsafe {
                    let _ = (self.rt.hip_mem_free)(p);
                }
            }
        }
    }
}

impl P2pRankEndpoint {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn generation(&self) -> u32 {
        *self.launch_mu.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One-way bootstrap (rank 0 exports a 64-byte `HipIpcMemHandle`, rank 1 opens it).
    /// Returns `Err` cleanly if `world != 2` or IPC/fine-grained allocation is unavailable.
    pub fn init_from_one_way_bootstrap(
        rt: Arc<HipRuntime>,
        device: i32,
        rank: usize,
        world: usize,
        slot_bytes: usize,
        share: impl FnOnce(Option<[u8; 128]>) -> Result<[u8; 128], String>,
    ) -> Result<Self, String> {
        if world != 2 {
            return Err(format!(
                "P2P AllReduce requires world_size == 2 (got {world})"
            ));
        }
        if rank >= 2 {
            return Err(format!("invalid rank {rank} for 2-rank P2P AllReduce"));
        }
        let slot_bytes = align_slot_bytes(slot_bytes)?;
        let flags_bytes = (P2P_AR_MAX_WGS as usize) * 4;
        // Combined layout on rank 0:
        //   [0 .. 2*slot)               stage_0to1 (rank 0 writes, rank 1 reads)
        //   [2*slot .. 4*slot)          stage_1to0 (rank 1 writes, rank 0 reads)
        //   [4*slot .. 4*slot+flags)    flags_0to1 (rank 0 writes, rank 1 reads)
        //   [4*slot+flags .. +2*flags)  flags_1to0 (rank 1 writes, rank 0 reads)
        let total_bytes = 4 * slot_bytes + 2 * flags_bytes;

        if rank == 0 {
            rt.set_device(device)
                .map_err(|e| format!("hipSetDevice({device}): {e}"))?;
            let base_ptr = alloc_finegrained_or_uncached(&rt, total_bytes)?;
            let base_guard = DeviceBufGuard::new(&rt, device, base_ptr);
            rt.memset_zero(base_guard.ptr, total_bytes)
                .map_err(|e| format!("memset_zero P2P IPC buffer: {e}"))?;
            let handle = rt
                .ipc_get_mem_handle(base_guard.ptr)
                .map_err(|e| format!("hipIpcGetMemHandle: {e}"))?;
            let msg = encode_bootstrap_payload(&handle, slot_bytes);
            let _ = share(Some(msg))?;
            let kernels = P2pKernels::compile_for_device(&rt, device)?;
            let base = base_guard.disarm();
            Ok(Self {
                rt,
                rank: 0,
                device,
                owned_ptrs: vec![base],
                ipc_opened_ptr: None,
                local_stage: base + (2 * slot_bytes) as u64,
                peer_stage: base,
                local_flags: base + (4 * slot_bytes + flags_bytes) as u64,
                peer_flags: base + (4 * slot_bytes) as u64,
                slot_bytes,
                launch_mu: Mutex::new(0),
                kernels,
            })
        } else {
            let msg = share(None)?;
            let (handle, remote_slot_bytes) = decode_bootstrap_payload(&msg)?;
            rt.set_device(device)
                .map_err(|e| format!("hipSetDevice({device}): {e}"))?;
            let remote_base = rt
                .ipc_open_mem_handle(handle)
                .map_err(|e| format!("hipIpcOpenMemHandle: {e}"))?;
            let kernels = match P2pKernels::compile_for_device(&rt, device) {
                Ok(k) => k,
                Err(e) => {
                    let _ = rt.ipc_close_mem_handle(remote_base);
                    return Err(e);
                }
            };
            Ok(Self {
                rt,
                rank: 1,
                device,
                owned_ptrs: Vec::new(),
                ipc_opened_ptr: Some(remote_base),
                local_stage: remote_base,
                peer_stage: remote_base + (2 * remote_slot_bytes) as u64,
                local_flags: remote_base + (4 * remote_slot_bytes) as u64,
                peer_flags: remote_base + (4 * remote_slot_bytes + flags_bytes) as u64,
                slot_bytes: remote_slot_bytes,
                launch_mu: Mutex::new(0),
                kernels,
            })
        }
    }

    /// Launch exact FP32 one-shot 2-rank P2P AllReduce on `stream` (`n` elements).
    /// Callers must serialize all launches for this rank on the same `HipStream` (double-buffering).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn all_reduce_f32(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        out: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let bytes = n * 4;
        if bytes > self.slot_bytes {
            return Err(format!(
                "p2p_ar exact_f32: payload {bytes} B > slot_bytes {}",
                self.slot_bytes
            ));
        }
        let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
        let slot_elems =
            u32::try_from(self.slot_bytes / 4).map_err(|_| "slot_elems exceeds u32".to_string())?;
        let chunks = n_u32.div_ceil(4);
        let grid_x = chunks.clamp(1, P2P_AR_MAX_WGS);

        let mut gen_guard = self.launch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let gen_val = gen_guard.wrapping_add(1);
        self.rt
            .set_device(self.device)
            .map_err(|e| format!("hipSetDevice({}): {e}", self.device))?;
        let mut a_x = x_local;
        let mut a_out = out;
        let mut a_ls = self.local_stage;
        let mut a_ps = self.peer_stage;
        let mut a_lf = self.local_flags;
        let mut a_pf = self.peer_flags;
        let mut a_n = n_u32;
        let mut a_gen = gen_val;
        let mut a_se = slot_elems;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut a_ls as *mut u64).cast(),
            (&mut a_ps as *mut u64).cast(),
            (&mut a_lf as *mut u64).cast(),
            (&mut a_pf as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
            (&mut a_gen as *mut u32).cast(),
            (&mut a_se as *mut u32).cast(),
        ];
        unsafe {
            self.kernels
                .oneshot_f32
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_oneshot_2rank_f32: {e}"))?;
        }
        *gen_guard = gen_val;
        P2P_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Launch BF16 I/O, FP32 accumulate one-shot 2-rank P2P AllReduce on `stream`.
    /// Callers must serialize all launches for this rank on the same `HipStream` (double-buffering).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn all_reduce_bf16(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        out: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let bytes = n * 2;
        if bytes > self.slot_bytes {
            return Err(format!(
                "p2p_ar bf16: payload {bytes} B > slot_bytes {}",
                self.slot_bytes
            ));
        }
        let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
        let slot_elems =
            u32::try_from(self.slot_bytes / 2).map_err(|_| "slot_elems exceeds u32".to_string())?;
        let chunks = n_u32.div_ceil(8);
        let grid_x = chunks.clamp(1, P2P_AR_MAX_WGS);

        let mut gen_guard = self.launch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let gen_val = gen_guard.wrapping_add(1);
        self.rt
            .set_device(self.device)
            .map_err(|e| format!("hipSetDevice({}): {e}", self.device))?;
        let mut a_x = x_local;
        let mut a_out = out;
        let mut a_ls = self.local_stage;
        let mut a_ps = self.peer_stage;
        let mut a_lf = self.local_flags;
        let mut a_pf = self.peer_flags;
        let mut a_n = n_u32;
        let mut a_gen = gen_val;
        let mut a_se = slot_elems;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut a_ls as *mut u64).cast(),
            (&mut a_ps as *mut u64).cast(),
            (&mut a_lf as *mut u64).cast(),
            (&mut a_pf as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
            (&mut a_gen as *mut u32).cast(),
            (&mut a_se as *mut u32).cast(),
        ];
        unsafe {
            self.kernels
                .oneshot_bf16
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_oneshot_2rank_bf16: {e}"))?;
        }
        *gen_guard = gen_val;
        P2P_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Launch fused `AllReduce(x_local, x_peer) + residual + RMSNorm` in one kernel.
    /// Callers must serialize all launches for this rank on the same `HipStream` (double-buffering).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn all_reduce_res_rmsnorm_f32(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        residual: HipDeviceptr,
        gamma: HipDeviceptr,
        beta: Option<HipDeviceptr>,
        norm_out: HipDeviceptr,
        res_out: Option<HipDeviceptr>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let n = rows.checked_mul(hidden).ok_or("rows*hidden overflow")?;
        if n == 0 {
            return Ok(());
        }
        let bytes = n * 4;
        if bytes > self.slot_bytes {
            return Err(format!(
                "p2p_ar fused: payload {bytes} B > slot_bytes {}",
                self.slot_bytes
            ));
        }
        let rows_u32 = u32::try_from(rows).map_err(|_| "rows exceeds u32".to_string())?;
        let hidden_u32 = u32::try_from(hidden).map_err(|_| "hidden exceeds u32".to_string())?;
        let slot_elems =
            u32::try_from(self.slot_bytes / 4).map_err(|_| "slot_elems exceeds u32".to_string())?;
        let grid_x = rows_u32.clamp(1, P2P_AR_MAX_WGS);

        let mut gen_guard = self.launch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let gen_val = gen_guard.wrapping_add(1);
        self.rt
            .set_device(self.device)
            .map_err(|e| format!("hipSetDevice({}): {e}", self.device))?;
        let mut a_x = x_local;
        let mut a_res = residual;
        let mut a_gamma = gamma;
        let mut a_beta = beta.unwrap_or(0);
        let mut a_nout = norm_out;
        let mut a_rout = res_out.unwrap_or(0);
        let mut a_ls = self.local_stage;
        let mut a_ps = self.peer_stage;
        let mut a_lf = self.local_flags;
        let mut a_pf = self.peer_flags;
        let mut a_rows = rows_u32;
        let mut a_hidden = hidden_u32;
        let mut a_eps = eps;
        let mut a_gen = gen_val;
        let mut a_se = slot_elems;
        let mut params: [*mut std::ffi::c_void; 15] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_res as *mut u64).cast(),
            (&mut a_gamma as *mut u64).cast(),
            (&mut a_beta as *mut u64).cast(),
            (&mut a_nout as *mut u64).cast(),
            (&mut a_rout as *mut u64).cast(),
            (&mut a_ls as *mut u64).cast(),
            (&mut a_ps as *mut u64).cast(),
            (&mut a_lf as *mut u64).cast(),
            (&mut a_pf as *mut u64).cast(),
            (&mut a_rows as *mut u32).cast(),
            (&mut a_hidden as *mut u32).cast(),
            (&mut a_eps as *mut f32).cast(),
            (&mut a_gen as *mut u32).cast(),
            (&mut a_se as *mut u32).cast(),
        ];
        unsafe {
            self.kernels
                .fused_ar_res_rmsnorm_f32
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_ar_res_rmsnorm_2rank_f32: {e}"))?;
        }
        *gen_guard = gen_val;
        P2P_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Launch 6-bit block-32 Walsh-Hadamard compressed 2-rank P2P AllReduce.
    /// Callers must serialize all launches for this rank on the same `HipStream` (double-buffering).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn all_reduce_wht6_f32(
        &self,
        stream: HipStream,
        x_local: HipDeviceptr,
        out: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let wire_bytes = wht6_slot_bytes(n);
        if wire_bytes > self.slot_bytes {
            return Err(format!(
                "p2p_ar wht6: wire {wire_bytes} B > slot_bytes {}",
                self.slot_bytes
            ));
        }
        let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
        let slot_bytes_u32 =
            u32::try_from(self.slot_bytes).map_err(|_| "slot_bytes exceeds u32".to_string())?;
        let blocks = n_u32.div_ceil(32);
        let grid_x = blocks.clamp(1, P2P_AR_MAX_WGS);

        let mut gen_guard = self.launch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let gen_val = gen_guard.wrapping_add(1);
        self.rt
            .set_device(self.device)
            .map_err(|e| format!("hipSetDevice({}): {e}", self.device))?;
        let mut a_x = x_local;
        let mut a_out = out;
        let mut a_ls = self.local_stage;
        let mut a_ps = self.peer_stage;
        let mut a_lf = self.local_flags;
        let mut a_pf = self.peer_flags;
        let mut a_n = n_u32;
        let mut a_gen = gen_val;
        let mut a_sb = slot_bytes_u32;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_x as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut a_ls as *mut u64).cast(),
            (&mut a_ps as *mut u64).cast(),
            (&mut a_lf as *mut u64).cast(),
            (&mut a_pf as *mut u64).cast(),
            (&mut a_n as *mut u32).cast(),
            (&mut a_gen as *mut u32).cast(),
            (&mut a_sb as *mut u32).cast(),
        ];
        unsafe {
            self.kernels
                .oneshot_wht6_f32
                .launch_checked(stream, (grid_x, 1, 1), (P2P_AR_BLOCK, 1, 1), 0, &mut params)
                .map_err(|e| format!("rocm_p2p_oneshot_2rank_wht6_f32: {e}"))?;
        }
        *gen_guard = gen_val;
        P2P_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Per-rank SDMA Pull state: dedicated non-blocking `ar_stream`, local-VRAM
/// double/quad-buffered TX/RX staging, and timing-disabled HIP events.
struct SdmaRankState {
    rt: Arc<HipRuntime>,
    device: i32,
    ar_stream: HipStream,
    local_tx: [HipDeviceptr; P2P_SDMA_SLOTS],
    peer_rx: [HipDeviceptr; P2P_SDMA_SLOTS],
    tx_slot_bytes: usize,
    rx_slot_bytes: usize,
    compute_done: [HipEvent; P2P_SDMA_SLOTS],
    tx_ready: [HipEvent; P2P_SDMA_SLOTS],
    pull_done: [HipEvent; P2P_SDMA_SLOTS],
    ar_done: [HipEvent; P2P_SDMA_SLOTS],
}

unsafe impl Send for SdmaRankState {}
unsafe impl Sync for SdmaRankState {}

impl SdmaRankState {
    fn new(
        rt: Arc<HipRuntime>,
        device: i32,
        tx_slot_bytes: usize,
        rx_slot_bytes: usize,
    ) -> Result<Self, String> {
        rt.set_device(device)
            .map_err(|e| format!("hipSetDevice({device}): {e}"))?;
        let mut st = Self {
            rt: rt.clone(),
            device,
            ar_stream: ptr::null_mut(),
            local_tx: [0; P2P_SDMA_SLOTS],
            peer_rx: [0; P2P_SDMA_SLOTS],
            tx_slot_bytes,
            rx_slot_bytes,
            compute_done: [ptr::null_mut(); P2P_SDMA_SLOTS],
            tx_ready: [ptr::null_mut(); P2P_SDMA_SLOTS],
            pull_done: [ptr::null_mut(); P2P_SDMA_SLOTS],
            ar_done: [ptr::null_mut(); P2P_SDMA_SLOTS],
        };
        st.ar_stream = rt
            .stream_create_with_flags(HIP_STREAM_NON_BLOCKING)
            .map_err(|e| format!("hipStreamCreateWithFlags(dev {device}): {e}"))?;
        for slot in 0..P2P_SDMA_SLOTS {
            st.local_tx[slot] = alloc_local_vram(&rt, tx_slot_bytes)
                .map_err(|e| format!("alloc local_tx[{slot}] (dev {device}): {e}"))?;
            st.peer_rx[slot] = alloc_local_vram(&rt, rx_slot_bytes)
                .map_err(|e| format!("alloc peer_rx[{slot}] (dev {device}): {e}"))?;
            st.compute_done[slot] = rt
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING)
                .map_err(|e| format!("hipEventCreateWithFlags(compute_done[{slot}]): {e}"))?;
            st.tx_ready[slot] = rt
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING)
                .map_err(|e| format!("hipEventCreateWithFlags(tx_ready[{slot}]): {e}"))?;
            st.pull_done[slot] = rt
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING)
                .map_err(|e| format!("hipEventCreateWithFlags(pull_done[{slot}]): {e}"))?;
            st.ar_done[slot] = rt
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING)
                .map_err(|e| format!("hipEventCreateWithFlags(ar_done[{slot}]): {e}"))?;
        }
        Ok(st)
    }
}

impl Drop for SdmaRankState {
    fn drop(&mut self) {
        let _ = self.rt.set_device(self.device);
        for evs in [
            &mut self.compute_done,
            &mut self.tx_ready,
            &mut self.pull_done,
            &mut self.ar_done,
        ] {
            for ev in evs.iter_mut() {
                if !ev.is_null() {
                    let _ = self.rt.event_destroy(*ev);
                    *ev = ptr::null_mut();
                }
            }
        }
        if !self.ar_stream.is_null() {
            let _ = self.rt.stream_destroy(self.ar_stream);
            self.ar_stream = ptr::null_mut();
        }
        for ptrs in [&mut self.local_tx, &mut self.peer_rx] {
            for p in ptrs.iter_mut() {
                if *p != 0 {
                    unsafe {
                        let _ = (self.rt.hip_mem_free)(*p);
                    }
                    *p = 0;
                }
            }
        }
    }
}

/// In-process 2-rank P2P-BAR + Pull Zero-CU SDMA AllReduce pair (`dev0` <-> `dev1`).
pub struct P2pAllReduce2Rank {
    rank0: P2pRankEndpoint,
    rank1: P2pRankEndpoint,
    sdma0: SdmaRankState,
    sdma1: SdmaRankState,
    sdma_mu: Mutex<u64>,
}

impl P2pAllReduce2Rank {
    pub fn new_in_process(
        rt: Arc<HipRuntime>,
        dev0: i32,
        dev1: i32,
        slot_bytes: usize,
    ) -> Result<Self, String> {
        if dev0 == dev1 {
            return Err("P2pAllReduce2Rank requires two distinct devices".to_string());
        }
        let can01 = rt
            .can_access_peer(dev0, dev1)
            .map_err(|e| format!("hipDeviceCanAccessPeer({dev0}, {dev1}): {e}"))?;
        let can10 = rt
            .can_access_peer(dev1, dev0)
            .map_err(|e| format!("hipDeviceCanAccessPeer({dev1}, {dev0}): {e}"))?;
        if !can01 || !can10 {
            return Err(format!(
                "P2P unavailable between dev {dev0} and dev {dev1} (can01={can01}, can10={can10})"
            ));
        }

        rt.set_device(dev0)
            .map_err(|e| format!("hipSetDevice({dev0}): {e}"))?;
        rt.enable_peer_access(dev1)
            .map_err(|e| format!("hipDeviceEnablePeerAccess({dev0}->{dev1}): {e}"))?;

        rt.set_device(dev1)
            .map_err(|e| format!("hipSetDevice({dev1}): {e}"))?;
        rt.enable_peer_access(dev0)
            .map_err(|e| format!("hipDeviceEnablePeerAccess({dev1}->{dev0}): {e}"))?;

        let slot_bytes = align_slot_bytes(slot_bytes)?;
        let stage_bytes = slot_bytes * 2;
        let flags_bytes = (P2P_AR_MAX_WGS as usize) * 4;

        rt.set_device(dev0)
            .map_err(|e| format!("hipSetDevice({dev0}): {e}"))?;
        let stage0_guard =
            DeviceBufGuard::new(&rt, dev0, alloc_finegrained_or_uncached(&rt, stage_bytes)?);
        let flags0_guard =
            DeviceBufGuard::new(&rt, dev0, alloc_uncached_or_finegrained(&rt, flags_bytes)?);
        rt.memset_zero(stage0_guard.ptr, stage_bytes)
            .map_err(|e| format!("memset stage0: {e}"))?;
        rt.memset_zero(flags0_guard.ptr, flags_bytes)
            .map_err(|e| format!("memset flags0: {e}"))?;

        rt.set_device(dev1)
            .map_err(|e| format!("hipSetDevice({dev1}): {e}"))?;
        let stage1_guard =
            DeviceBufGuard::new(&rt, dev1, alloc_finegrained_or_uncached(&rt, stage_bytes)?);
        let flags1_guard =
            DeviceBufGuard::new(&rt, dev1, alloc_uncached_or_finegrained(&rt, flags_bytes)?);
        rt.memset_zero(stage1_guard.ptr, stage_bytes)
            .map_err(|e| format!("memset stage1: {e}"))?;
        rt.memset_zero(flags1_guard.ptr, flags_bytes)
            .map_err(|e| format!("memset flags1: {e}"))?;

        let k0 = P2pKernels::compile_for_device(&rt, dev0)?;
        let k1 = P2pKernels::compile_for_device(&rt, dev1)?;

        let tx_slot_bytes = wht6_slot_bytes(slot_bytes / 4).max(4096);
        let sdma0 = SdmaRankState::new(rt.clone(), dev0, tx_slot_bytes, slot_bytes)?;
        let sdma1 = SdmaRankState::new(rt.clone(), dev1, tx_slot_bytes, slot_bytes)?;

        let stage0 = stage0_guard.disarm();
        let flags0 = flags0_guard.disarm();
        let stage1 = stage1_guard.disarm();
        let flags1 = flags1_guard.disarm();

        let rank0 = P2pRankEndpoint {
            rt: rt.clone(),
            rank: 0,
            device: dev0,
            owned_ptrs: vec![stage0, flags0],
            ipc_opened_ptr: None,
            local_stage: stage0,
            peer_stage: stage1,
            local_flags: flags0,
            peer_flags: flags1,
            slot_bytes,
            launch_mu: Mutex::new(0),
            kernels: k0,
        };
        let rank1 = P2pRankEndpoint {
            rt,
            rank: 1,
            device: dev1,
            owned_ptrs: vec![stage1, flags1],
            ipc_opened_ptr: None,
            local_stage: stage1,
            peer_stage: stage0,
            local_flags: flags1,
            peer_flags: flags0,
            slot_bytes,
            launch_mu: Mutex::new(0),
            kernels: k1,
        };
        Ok(Self {
            rank0,
            rank1,
            sdma0,
            sdma1,
            sdma_mu: Mutex::new(0),
        })
    }

    pub fn rank(&self, r: usize) -> &P2pRankEndpoint {
        match r {
            0 => &self.rank0,
            1 => &self.rank1,
            _ => panic!("P2pAllReduce2Rank only has ranks 0 and 1 (got {r})"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_f32_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        self.rank0.all_reduce_f32(stream0, x0, out0, n)?;
        self.rank1.all_reduce_f32(stream1, x1, out1, n)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_bf16_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        self.rank0.all_reduce_bf16(stream0, x0, out0, n)?;
        self.rank1.all_reduce_bf16(stream1, x1, out1, n)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_res_rmsnorm_f32_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        res0: HipDeviceptr,
        gamma0: HipDeviceptr,
        beta0: Option<HipDeviceptr>,
        norm_out0: HipDeviceptr,
        res_out0: Option<HipDeviceptr>,
        stream1: HipStream,
        x1: HipDeviceptr,
        res1: HipDeviceptr,
        gamma1: HipDeviceptr,
        beta1: Option<HipDeviceptr>,
        norm_out1: HipDeviceptr,
        res_out1: Option<HipDeviceptr>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.rank0.all_reduce_res_rmsnorm_f32(
            stream0, x0, res0, gamma0, beta0, norm_out0, res_out0, rows, hidden, eps,
        )?;
        self.rank1.all_reduce_res_rmsnorm_f32(
            stream1, x1, res1, gamma1, beta1, norm_out1, res_out1, rows, hidden, eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_wht6_f32_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        self.rank0.all_reduce_wht6_f32(stream0, x0, out0, n)?;
        self.rank1.all_reduce_wht6_f32(stream1, x1, out1, n)
    }

    /// Pull Zero-CU SDMA exact FP32 AllReduce (`hipMemcpyPeerAsync` on `ar_stream` + local reduce).
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_exact_sdma_f32_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        let _ = self.enqueue_sdma_slice(
            SdmaArVariant::ExactF32,
            stream0,
            x0,
            out0,
            stream1,
            x1,
            out1,
            n,
            true,
        )?;
        Ok(())
    }

    /// Pull Zero-CU SDMA exact BF16 AllReduce (`hipMemcpyPeerAsync` on `ar_stream` + local reduce).
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_exact_sdma_bf16_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        let _ = self.enqueue_sdma_slice(
            SdmaArVariant::ExactBf16,
            stream0,
            x0,
            out0,
            stream1,
            x1,
            out1,
            n,
            true,
        )?;
        Ok(())
    }

    /// Pull Zero-CU SDMA WHT6 AllReduce (`wht6_pack_local` -> `hipMemcpyPeerAsync` -> `wht6_unpack_add_local`).
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_wht6_sdma_f32_pair(
        &self,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
    ) -> Result<(), String> {
        let _ = self.enqueue_sdma_slice(
            SdmaArVariant::Wht6F32,
            stream0,
            x0,
            out0,
            stream1,
            x1,
            out1,
            n,
            true,
        )?;
        Ok(())
    }

    /// Row-sliced compute + SDMA Pull AllReduce overlap pipeline across `num_slices` row partitions.
    ///
    /// For each slice `(slice_idx, row_start, row_count)`, `launch_slice_compute` emits slice work on
    /// `stream0`/`stream1` and `ar_stream` immediately pulls & reduces completed slice `i` while
    /// compute streams proceed to slice `i + 1`. Both compute streams wait on the final slice's
    /// `ar_done` event before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn run_row_sliced_sdma_pair(
        &self,
        variant: SdmaArVariant,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        rows: usize,
        cols: usize,
        num_slices: usize,
        mut launch_slice_compute: impl FnMut(usize, usize, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        let slices = partition_rows(rows, num_slices);
        if slices.is_empty() || cols == 0 {
            return Ok(());
        }
        let elem_bytes = variant.elem_bytes();
        let mut last_slot: Option<usize> = None;
        for (slice_idx, (row_start, row_count)) in slices.into_iter().enumerate() {
            launch_slice_compute(slice_idx, row_start, row_count)?;
            let elems = row_count
                .checked_mul(cols)
                .ok_or_else(|| "slice elems overflow".to_string())?;
            let byte_off = (row_start * cols * elem_bytes) as u64;
            if let Some(slot) = self.enqueue_sdma_slice(
                variant,
                stream0,
                x0 + byte_off,
                out0 + byte_off,
                stream1,
                x1 + byte_off,
                out1 + byte_off,
                elems,
                false,
            )? {
                last_slot = Some(slot);
            }
        }
        if let Some(slot) = last_slot {
            self.wait_sdma_on_streams(stream0, stream1, slot)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_sdma_slice(
        &self,
        variant: SdmaArVariant,
        stream0: HipStream,
        x0: HipDeviceptr,
        out0: HipDeviceptr,
        stream1: HipStream,
        x1: HipDeviceptr,
        out1: HipDeviceptr,
        n: usize,
        wait_on_compute: bool,
    ) -> Result<Option<usize>, String> {
        if n == 0 {
            return Ok(None);
        }
        let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
        let wire_bytes = match variant {
            SdmaArVariant::ExactF32 => {
                let bytes = n * 4;
                if bytes > self.sdma0.rx_slot_bytes {
                    return Err(format!(
                        "p2p_ar exact_sdma_f32: payload {bytes} B > slot_bytes {}",
                        self.sdma0.rx_slot_bytes
                    ));
                }
                bytes
            }
            SdmaArVariant::ExactBf16 => {
                let bytes = n * 2;
                if bytes > self.sdma0.rx_slot_bytes {
                    return Err(format!(
                        "p2p_ar exact_sdma_bf16: payload {bytes} B > slot_bytes {}",
                        self.sdma0.rx_slot_bytes
                    ));
                }
                bytes
            }
            SdmaArVariant::Wht6F32 => {
                let bytes = wht6_slot_bytes(n);
                if bytes > self.sdma0.tx_slot_bytes || bytes > self.sdma0.rx_slot_bytes {
                    return Err(format!(
                        "p2p_ar wht6_sdma: wire {bytes} B > tx/rx slot_bytes ({}/{})",
                        self.sdma0.tx_slot_bytes, self.sdma0.rx_slot_bytes
                    ));
                }
                bytes
            }
        };

        let mut gen_guard = self.sdma_mu.lock().unwrap_or_else(|e| e.into_inner());
        let gen_idx = *gen_guard;
        let slot = (gen_idx as usize) % P2P_SDMA_SLOTS;
        let slot_reused = gen_idx >= P2P_SDMA_SLOTS as u64;
        let rt = &self.rank0.rt;
        let d0 = self.sdma0.device;
        let d1 = self.sdma1.device;

        match variant {
            SdmaArVariant::ExactF32 | SdmaArVariant::ExactBf16 => {
                let bf16 = matches!(variant, SdmaArVariant::ExactBf16);
                rt.set_device(d0)
                    .map_err(|e| format!("set_device({d0}): {e}"))?;
                rt.event_record(self.sdma0.tx_ready[slot], stream0)
                    .map_err(|e| format!("event_record(tx_ready0): {e}"))?;

                rt.set_device(d1)
                    .map_err(|e| format!("set_device({d1}): {e}"))?;
                rt.event_record(self.sdma1.tx_ready[slot], stream1)
                    .map_err(|e| format!("event_record(tx_ready1): {e}"))?;

                rt.set_device(d0)
                    .map_err(|e| format!("set_device({d0}): {e}"))?;
                rt.stream_wait_event(self.sdma0.ar_stream, self.sdma1.tx_ready[slot], 0)
                    .map_err(|e| format!("wait(tx_ready1): {e}"))?;
                rt.memcpy_peer_async(
                    self.sdma0.peer_rx[slot],
                    d0,
                    x1,
                    d1,
                    wire_bytes,
                    self.sdma0.ar_stream,
                )
                .map_err(|e| format!("memcpy_peer_async(1->0): {e}"))?;
                rt.event_record(self.sdma0.pull_done[slot], self.sdma0.ar_stream)
                    .map_err(|e| format!("event_record(pull_done0): {e}"))?;

                rt.set_device(d1)
                    .map_err(|e| format!("set_device({d1}): {e}"))?;
                rt.stream_wait_event(self.sdma1.ar_stream, self.sdma0.tx_ready[slot], 0)
                    .map_err(|e| format!("wait(tx_ready0): {e}"))?;
                rt.memcpy_peer_async(
                    self.sdma1.peer_rx[slot],
                    d1,
                    x0,
                    d0,
                    wire_bytes,
                    self.sdma1.ar_stream,
                )
                .map_err(|e| format!("memcpy_peer_async(0->1): {e}"))?;
                rt.event_record(self.sdma1.pull_done[slot], self.sdma1.ar_stream)
                    .map_err(|e| format!("event_record(pull_done1): {e}"))?;

                // Ensure peer SDMA finished reading `x` before local reduce writes `out` (in-place safe).
                rt.set_device(d0)
                    .map_err(|e| format!("set_device({d0}): {e}"))?;
                rt.stream_wait_event(self.sdma0.ar_stream, self.sdma1.pull_done[slot], 0)
                    .map_err(|e| format!("wait(pull_done1): {e}"))?;
                self.rank0.kernels.launch_exact_add_local(
                    bf16,
                    self.sdma0.ar_stream,
                    x0,
                    self.sdma0.peer_rx[slot],
                    out0,
                    n_u32,
                )?;
                rt.event_record(self.sdma0.ar_done[slot], self.sdma0.ar_stream)
                    .map_err(|e| format!("event_record(ar_done0): {e}"))?;

                rt.set_device(d1)
                    .map_err(|e| format!("set_device({d1}): {e}"))?;
                rt.stream_wait_event(self.sdma1.ar_stream, self.sdma0.pull_done[slot], 0)
                    .map_err(|e| format!("wait(pull_done0): {e}"))?;
                self.rank1.kernels.launch_exact_add_local(
                    bf16,
                    self.sdma1.ar_stream,
                    x1,
                    self.sdma1.peer_rx[slot],
                    out1,
                    n_u32,
                )?;
                rt.event_record(self.sdma1.ar_done[slot], self.sdma1.ar_stream)
                    .map_err(|e| format!("event_record(ar_done1): {e}"))?;
            }
            SdmaArVariant::Wht6F32 => {
                rt.set_device(d0)
                    .map_err(|e| format!("set_device({d0}): {e}"))?;
                rt.event_record(self.sdma0.compute_done[slot], stream0)
                    .map_err(|e| format!("event_record(compute_done0): {e}"))?;
                rt.stream_wait_event(self.sdma0.ar_stream, self.sdma0.compute_done[slot], 0)
                    .map_err(|e| format!("wait(compute_done0): {e}"))?;
                if slot_reused {
                    rt.stream_wait_event(self.sdma0.ar_stream, self.sdma1.pull_done[slot], 0)
                        .map_err(|e| format!("wait(peer_pull_done1): {e}"))?;
                }
                self.rank0.kernels.launch_wht6_pack_local_f32(
                    self.sdma0.ar_stream,
                    x0,
                    self.sdma0.local_tx[slot],
                    n_u32,
                )?;
                rt.event_record(self.sdma0.tx_ready[slot], self.sdma0.ar_stream)
                    .map_err(|e| format!("event_record(tx_ready0): {e}"))?;

                rt.set_device(d1)
                    .map_err(|e| format!("set_device({d1}): {e}"))?;
                rt.event_record(self.sdma1.compute_done[slot], stream1)
                    .map_err(|e| format!("event_record(compute_done1): {e}"))?;
                rt.stream_wait_event(self.sdma1.ar_stream, self.sdma1.compute_done[slot], 0)
                    .map_err(|e| format!("wait(compute_done1): {e}"))?;
                if slot_reused {
                    rt.stream_wait_event(self.sdma1.ar_stream, self.sdma0.pull_done[slot], 0)
                        .map_err(|e| format!("wait(peer_pull_done0): {e}"))?;
                }
                self.rank1.kernels.launch_wht6_pack_local_f32(
                    self.sdma1.ar_stream,
                    x1,
                    self.sdma1.local_tx[slot],
                    n_u32,
                )?;
                rt.event_record(self.sdma1.tx_ready[slot], self.sdma1.ar_stream)
                    .map_err(|e| format!("event_record(tx_ready1): {e}"))?;

                rt.set_device(d0)
                    .map_err(|e| format!("set_device({d0}): {e}"))?;
                rt.stream_wait_event(self.sdma0.ar_stream, self.sdma1.tx_ready[slot], 0)
                    .map_err(|e| format!("wait(tx_ready1): {e}"))?;
                rt.memcpy_peer_async(
                    self.sdma0.peer_rx[slot],
                    d0,
                    self.sdma1.local_tx[slot],
                    d1,
                    wire_bytes,
                    self.sdma0.ar_stream,
                )
                .map_err(|e| format!("memcpy_peer_async(1->0): {e}"))?;
                rt.event_record(self.sdma0.pull_done[slot], self.sdma0.ar_stream)
                    .map_err(|e| format!("event_record(pull_done0): {e}"))?;
                self.rank0.kernels.launch_wht6_unpack_add_local_f32(
                    self.sdma0.ar_stream,
                    x0,
                    self.sdma0.peer_rx[slot],
                    out0,
                    n_u32,
                )?;
                rt.event_record(self.sdma0.ar_done[slot], self.sdma0.ar_stream)
                    .map_err(|e| format!("event_record(ar_done0): {e}"))?;

                rt.set_device(d1)
                    .map_err(|e| format!("set_device({d1}): {e}"))?;
                rt.stream_wait_event(self.sdma1.ar_stream, self.sdma0.tx_ready[slot], 0)
                    .map_err(|e| format!("wait(tx_ready0): {e}"))?;
                rt.memcpy_peer_async(
                    self.sdma1.peer_rx[slot],
                    d1,
                    self.sdma0.local_tx[slot],
                    d0,
                    wire_bytes,
                    self.sdma1.ar_stream,
                )
                .map_err(|e| format!("memcpy_peer_async(0->1): {e}"))?;
                rt.event_record(self.sdma1.pull_done[slot], self.sdma1.ar_stream)
                    .map_err(|e| format!("event_record(pull_done1): {e}"))?;
                self.rank1.kernels.launch_wht6_unpack_add_local_f32(
                    self.sdma1.ar_stream,
                    x1,
                    self.sdma1.peer_rx[slot],
                    out1,
                    n_u32,
                )?;
                rt.event_record(self.sdma1.ar_done[slot], self.sdma1.ar_stream)
                    .map_err(|e| format!("event_record(ar_done1): {e}"))?;
            }
        }

        if wait_on_compute {
            self.wait_sdma_on_streams(stream0, stream1, slot)?;
        }
        *gen_guard = gen_idx.wrapping_add(1);
        P2P_CALLS.fetch_add(2, Ordering::Relaxed);
        Ok(Some(slot))
    }

    fn wait_sdma_on_streams(
        &self,
        stream0: HipStream,
        stream1: HipStream,
        slot: usize,
    ) -> Result<(), String> {
        let rt = &self.rank0.rt;
        let d0 = self.sdma0.device;
        let d1 = self.sdma1.device;
        rt.set_device(d0)
            .map_err(|e| format!("set_device({d0}): {e}"))?;
        rt.stream_wait_event(stream0, self.sdma0.ar_done[slot], 0)
            .map_err(|e| format!("stream_wait_event(stream0, ar_done0): {e}"))?;
        rt.set_device(d1)
            .map_err(|e| format!("set_device({d1}): {e}"))?;
        rt.stream_wait_event(stream1, self.sdma1.ar_done[slot], 0)
            .map_err(|e| format!("stream_wait_event(stream1, ar_done1): {e}"))?;
        Ok(())
    }
}

fn alloc_local_vram(rt: &HipRuntime, bytes: usize) -> Result<HipDeviceptr, String> {
    let mut ptr: HipDeviceptr = 0;
    unsafe { (rt.hip_mem_alloc)(&mut ptr, bytes.max(1)).ok() }
        .map_err(|e| format!("hipMalloc ({bytes} B): {e}"))?;
    Ok(ptr)
}

fn alloc_ext_coherent(
    rt: &HipRuntime,
    bytes: usize,
    primary_flag: u32,
    secondary_flag: u32,
) -> Result<HipDeviceptr, String> {
    let e1 = match rt.ext_malloc_with_flags(bytes, primary_flag) {
        Ok(p) => return Ok(p),
        Err(e) => e,
    };
    let e2 = match rt.ext_malloc_with_flags(bytes, secondary_flag) {
        Ok(p) => return Ok(p),
        Err(e) => e,
    };
    Err(format!(
        "hipExtMallocWithFlags coherent staging ({bytes} B) unavailable: primary={e1}, secondary={e2}"
    ))
}

fn alloc_finegrained_or_uncached(rt: &HipRuntime, bytes: usize) -> Result<HipDeviceptr, String> {
    alloc_ext_coherent(
        rt,
        bytes,
        HIP_DEVICE_MALLOC_FINEGRAINED,
        HIP_DEVICE_MALLOC_UNCACHED,
    )
}

fn alloc_uncached_or_finegrained(rt: &HipRuntime, bytes: usize) -> Result<HipDeviceptr, String> {
    alloc_ext_coherent(
        rt,
        bytes,
        HIP_DEVICE_MALLOC_UNCACHED,
        HIP_DEVICE_MALLOC_FINEGRAINED,
    )
}

pub(crate) fn encode_bootstrap_payload(handle: &HipIpcMemHandle, slot_bytes: usize) -> [u8; 128] {
    let mut out = [0u8; 128];
    out[0..8].copy_from_slice(&BOOTSTRAP_MAGIC);
    out[8..16].copy_from_slice(&(slot_bytes as u64).to_le_bytes());
    out[16..80].copy_from_slice(&handle.reserved);
    out
}

pub(crate) fn is_p2p_bootstrap_payload(bytes: &[u8; 128]) -> bool {
    bytes[0..8] == BOOTSTRAP_MAGIC
}

pub(crate) fn decode_bootstrap_payload(
    bytes: &[u8; 128],
) -> Result<(HipIpcMemHandle, usize), String> {
    if !is_p2p_bootstrap_payload(bytes) {
        return Err("bootstrap payload does not carry RLXP2P01 magic".to_string());
    }
    let raw_slot_bytes = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let slot_bytes_u32 = u32::try_from(raw_slot_bytes)
        .map_err(|_| format!("bootstrap slot_bytes {raw_slot_bytes} exceeds u32::MAX"))?;
    let slot_bytes = slot_bytes_u32 as usize;
    if slot_bytes < 4096 || !slot_bytes.is_multiple_of(16) {
        return Err(format!(
            "bootstrap slot_bytes {slot_bytes} must be >= 4096 and 16-byte aligned"
        ));
    }
    let mut reserved = [0u8; 64];
    reserved.copy_from_slice(&bytes[16..80]);
    Ok((HipIpcMemHandle { reserved }, slot_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_env_modes() {
        assert_eq!(P2pArMode::parse("off").unwrap(), P2pArMode::Off);
        assert_eq!(P2pArMode::parse("0").unwrap(), P2pArMode::Off);
        assert_eq!(P2pArMode::parse("false").unwrap(), P2pArMode::Off);
        assert_eq!(P2pArMode::parse("exact").unwrap(), P2pArMode::Exact);
        assert_eq!(P2pArMode::parse("fused").unwrap(), P2pArMode::Fused);
        assert_eq!(P2pArMode::parse("wht6").unwrap(), P2pArMode::Wht6);
        assert_eq!(
            P2pArMode::parse("exact_sdma").unwrap(),
            P2pArMode::ExactSdma
        );
        assert_eq!(P2pArMode::parse("wht6_sdma").unwrap(), P2pArMode::Wht6Sdma);
        assert_eq!(P2pArMode::ExactSdma.as_str(), "exact_sdma");
        assert_eq!(P2pArMode::Wht6Sdma.as_str(), "wht6_sdma");
        assert!(P2pArMode::parse("bogus").is_err());

        let _g = rlx_ir::env::scoped("RLX_ROCM_P2P_AR", "wht6_sdma");
        assert_eq!(P2pArMode::from_env(), P2pArMode::Wht6Sdma);
    }

    #[test]
    fn partitions_rows_evenly_and_handles_remainders() {
        assert_eq!(partition_rows(2048, 2), vec![(0, 1024), (1024, 1024)]);
        assert_eq!(
            partition_rows(2048, 4),
            vec![(0, 512), (512, 512), (1024, 512), (1536, 512)]
        );
        assert_eq!(partition_rows(5, 3), vec![(0, 2), (2, 2), (4, 1)]);
        assert_eq!(partition_rows(2, 4), vec![(0, 1), (1, 1)]);
        assert!(partition_rows(0, 4).is_empty());
        assert!(partition_rows(4, 0).is_empty());
    }

    #[test]
    fn bootstrap_payload_roundtrip() {
        let mut h = HipIpcMemHandle {
            reserved: [0u8; 64],
        };
        for (i, b) in h.reserved.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let enc = encode_bootstrap_payload(&h, DEFAULT_SLOT_BYTES);
        assert!(is_p2p_bootstrap_payload(&enc));
        let (dec_h, dec_slot) = decode_bootstrap_payload(&enc).unwrap();
        assert_eq!(dec_h, h);
        assert_eq!(dec_slot, DEFAULT_SLOT_BYTES);
    }

    #[test]
    fn wht6_slot_bytes_and_cpu_reference_roundtrip() {
        assert_eq!(wht6_slot_bytes(1024), 32 * 26);
        assert_eq!(wht6_slot_bytes(2048), 64 * 26);

        // Verify the 4-values-per-3-bytes 6-bit packer + 32-point WHT math.
        let mut q = [0u32; 32];
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i * 5 + 3) % 63) as u32;
        }
        let mut w = [0u32; 6];
        for lane in 0..6 {
            let base = if lane >= 3 { 16 } else { 0 };
            let m3 = lane % 3;
            w[lane] = match m3 {
                0 => {
                    q[base]
                        | (q[base + 1] << 6)
                        | (q[base + 2] << 12)
                        | (q[base + 3] << 18)
                        | (q[base + 4] << 24)
                        | (q[base + 5] << 30)
                }
                1 => {
                    (q[base + 5] >> 2)
                        | (q[base + 6] << 4)
                        | (q[base + 7] << 10)
                        | (q[base + 8] << 16)
                        | (q[base + 9] << 22)
                        | (q[base + 10] << 28)
                }
                _ => {
                    (q[base + 10] >> 4)
                        | (q[base + 11] << 2)
                        | (q[base + 12] << 8)
                        | (q[base + 13] << 14)
                        | (q[base + 14] << 20)
                        | (q[base + 15] << 26)
                }
            };
        }
        for (lane, &orig) in q.iter().enumerate() {
            let bit_off = lane * 6;
            let w_idx = bit_off >> 5;
            let sh = bit_off & 31;
            let mut u = (w[w_idx] >> sh) & 63;
            if sh > 26 {
                u |= (w[w_idx + 1] << (32 - sh)) & 63;
            }
            assert_eq!(u, orig, "mismatch at lane {lane}");
        }
    }

    #[test]
    fn non_two_world_size_returns_err() {
        let Some(rt) = HipRuntime::load() else {
            return;
        };
        let res = P2pRankEndpoint::init_from_one_way_bootstrap(
            rt,
            0,
            0,
            4,
            DEFAULT_SLOT_BYTES,
            |_| unreachable!(),
        );
        assert!(res.is_err());
    }

    #[test]
    fn ipc_mode_support_matches_wave2a_only() {
        assert!(!P2pArMode::Off.is_ipc_all_reduce_supported());
        assert!(P2pArMode::Exact.is_ipc_all_reduce_supported());
        assert!(!P2pArMode::Fused.is_ipc_all_reduce_supported());
        assert!(P2pArMode::Wht6.is_ipc_all_reduce_supported());
        assert!(!P2pArMode::ExactSdma.is_ipc_all_reduce_supported());
        assert!(!P2pArMode::Wht6Sdma.is_ipc_all_reduce_supported());
    }

    #[test]
    fn decode_bootstrap_rejects_unaligned_or_small_slot_bytes() {
        let h = HipIpcMemHandle {
            reserved: [0u8; 64],
        };
        for bad in [0usize, 2048, 4097, (u32::MAX as usize) + 16] {
            let mut enc = [0u8; 128];
            enc[0..8].copy_from_slice(&BOOTSTRAP_MAGIC);
            enc[8..16].copy_from_slice(&(bad as u64).to_le_bytes());
            assert!(
                decode_bootstrap_payload(&enc).is_err(),
                "expected Err for slot_bytes={bad}"
            );
        }
        assert_eq!(
            decode_bootstrap_payload(&encode_bootstrap_payload(&h, 4096))
                .unwrap()
                .1,
            4096
        );
        assert_eq!(
            decode_bootstrap_payload(&encode_bootstrap_payload(&h, DEFAULT_SLOT_BYTES))
                .unwrap()
                .1,
            DEFAULT_SLOT_BYTES
        );
    }
}
