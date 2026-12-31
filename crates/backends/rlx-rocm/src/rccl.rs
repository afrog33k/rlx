// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RCCL device-resident collectives for ROCm (`rccl` feature): the ROCm
//! counterpart of `rlx-cuda`'s NCCL seam. Register a communicator under a
//! group id ([`init_with_bootstrap`]) and the in-graph
//! `collective.all_reduce` / `collective.all_gather` of that group run
//! GPU-to-GPU on the context's default stream instead of through the host.
//!
//! `librccl` is opened at run time (it exports the `nccl*` C API), so a build
//! with the feature still loads where RCCL is not installed; [`init_with_bootstrap`]
//! then fails with a clear error.

use crate::hip::HipDeviceptr;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, OnceLock, RwLock};

#[repr(C)]
#[derive(Clone, Copy)]
struct UniqueId {
    internal: [c_char; 128],
}

type Comm = *mut c_void;
type FnGetUniqueId = unsafe extern "C" fn(*mut UniqueId) -> c_int;
type FnCommInitRank = unsafe extern "C" fn(*mut Comm, c_int, UniqueId, c_int) -> c_int;
type FnAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    Comm,
    *mut c_void,
) -> c_int;
type FnAllGather =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, Comm, *mut c_void) -> c_int;
type FnCommDestroy = unsafe extern "C" fn(Comm) -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

/// `ncclDataType_t`: ncclFloat32.
const FLOAT32: c_int = 7;
/// `ncclDataType_t`: ncclFloat16.
const FLOAT16: c_int = 6;
/// `ncclDataType_t`: ncclBfloat16.
const BFLOAT16: c_int = 9;

/// The `ncclDataType_t` that carries `dtype` on the wire.
fn nccl_dtype(dtype: rlx_ir::DType) -> c_int {
    match dtype {
        rlx_ir::DType::F32 => FLOAT32,
        rlx_ir::DType::F16 => FLOAT16,
        rlx_ir::DType::BF16 => BFLOAT16,
        other => panic!("rlx-rocm: RCCL has no wire dtype for {other:?}"),
    }
}

struct Rccl {
    _lib: libloading::Library,
    get_unique_id: FnGetUniqueId,
    comm_init_rank: FnCommInitRank,
    all_reduce: FnAllReduce,
    all_gather: FnAllGather,
    comm_destroy: FnCommDestroy,
    get_error_string: FnGetErrorString,
}

fn rccl() -> Result<&'static Rccl, String> {
    static R: OnceLock<Result<Rccl, String>> = OnceLock::new();
    R.get_or_init(|| unsafe {
        let lib = ["librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so"]
            .iter()
            .find_map(|p| libloading::Library::new(p).ok())
            .ok_or("librccl not found (install RCCL)")?;
        macro_rules! sym {
            ($name:literal, $t:ty) => {
                *lib.get::<$t>($name)
                    .map_err(|e| format!("librccl: {}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        Ok(Rccl {
            get_unique_id: sym!(b"ncclGetUniqueId", FnGetUniqueId),
            comm_init_rank: sym!(b"ncclCommInitRank", FnCommInitRank),
            all_reduce: sym!(b"ncclAllReduce", FnAllReduce),
            all_gather: sym!(b"ncclAllGather", FnAllGather),
            comm_destroy: sym!(b"ncclCommDestroy", FnCommDestroy),
            get_error_string: sym!(b"ncclGetErrorString", FnGetErrorString),
            _lib: lib,
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn check(r: &Rccl, code: c_int, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr((r.get_error_string)(code)) }.to_string_lossy();
    Err(format!("rccl {what}: {msg} ({code})"))
}

/// A registered RCCL (or 2-rank P2P-BAR) communicator.
pub struct RcclComm {
    comm: Comm,
    world: usize,
    p2p: Option<Arc<crate::p2p_ar::P2pRankEndpoint>>,
}

unsafe impl Send for RcclComm {}
unsafe impl Sync for RcclComm {}

impl Drop for RcclComm {
    fn drop(&mut self) {
        if !self.comm.is_null()
            && let Ok(r) = rccl()
        {
            unsafe {
                let _ = (r.comm_destroy)(self.comm);
            }
        }
    }
}

fn comms() -> &'static RwLock<HashMap<u64, Arc<RcclComm>>> {
    static C: OnceLock<RwLock<HashMap<u64, Arc<RcclComm>>>> = OnceLock::new();
    C.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Register an already-constructed 2-rank P2P endpoint under `group_id`.
pub fn register_p2p(group_id: u64, endpoint: Arc<crate::p2p_ar::P2pRankEndpoint>) -> Arc<RcclComm> {
    let c = Arc::new(RcclComm {
        comm: std::ptr::null_mut(),
        world: 2,
        p2p: Some(endpoint),
    });
    comms().write().unwrap().insert(group_id, c.clone());
    c
}

/// Build and register this rank's communicator for `group_id`. `share` hands
/// rank 0's 128-byte id around: rank 0 calls it with `Some(its id)`, the
/// others with `None`, and every rank gets rank 0's id back.
///
/// When `world == 2` and `RLX_ROCM_P2P_AR` selects a supported 2-rank IPC mode (`exact|wht6`),
/// attempts 2-rank P2P-BAR IPC initialization first and safely falls back to RCCL if P2P/IPC
/// setup is unavailable. Unsupported modes (`fused`, `exact_sdma`, `wht6_sdma`) return an error
/// rather than silently substituting Wave 2A polling.
pub fn init_with_bootstrap(
    group_id: u64,
    rank: usize,
    world: usize,
    share: impl FnOnce(Option<[u8; 128]>) -> Result<[u8; 128], String>,
) -> Result<Arc<RcclComm>, String> {
    let ctx = crate::device::rocm_context().ok_or("no ROCm device")?;
    let p2p_mode = crate::p2p_ar::P2pArMode::from_env();
    if world == 2 && p2p_mode != crate::p2p_ar::P2pArMode::Off {
        if !p2p_mode.is_ipc_all_reduce_supported() {
            return Err(format!(
                "rlx-rocm: RLX_ROCM_P2P_AR={} is not supported by IPC collective bootstrap (use exact or wht6, or P2pAllReduce2Rank in-process)",
                p2p_mode.as_str()
            ));
        }
        if rank == 0 {
            let mut slot_share = Some(share);
            let p2p_res = crate::p2p_ar::P2pRankEndpoint::init_from_one_way_bootstrap(
                ctx.runtime.clone(),
                ctx.ordinal,
                rank,
                world,
                crate::p2p_ar::DEFAULT_SLOT_BYTES,
                |mine| {
                    let s = slot_share.take().unwrap();
                    s(mine)
                },
            );
            match p2p_res {
                Ok(ep) => {
                    return Ok(register_p2p(group_id, Arc::new(ep)));
                }
                Err(e) => {
                    // If `share` was already consumed, propagate the transport error;
                    // otherwise fall back to standard RCCL below.
                    if slot_share.is_none() {
                        return Err(e);
                    }
                    if rlx_ir::env::flag("RLX_VERBOSE") {
                        eprintln!("rlx-rocm: P2P AR init skipped ({e}); falling back to RCCL");
                    }
                    let share = slot_share.take().unwrap();
                    return init_rccl_only(group_id, rank, world, share);
                }
            }
        } else {
            let bytes = share(None)?;
            if crate::p2p_ar::is_p2p_bootstrap_payload(&bytes) {
                let ep = crate::p2p_ar::P2pRankEndpoint::init_from_one_way_bootstrap(
                    ctx.runtime.clone(),
                    ctx.ordinal,
                    rank,
                    world,
                    crate::p2p_ar::DEFAULT_SLOT_BYTES,
                    |_| Ok(bytes),
                )?;
                return Ok(register_p2p(group_id, Arc::new(ep)));
            }
            return init_rccl_from_bytes(group_id, rank, world, bytes);
        }
    }
    init_rccl_only(group_id, rank, world, share)
}

fn init_rccl_only(
    group_id: u64,
    rank: usize,
    world: usize,
    share: impl FnOnce(Option<[u8; 128]>) -> Result<[u8; 128], String>,
) -> Result<Arc<RcclComm>, String> {
    let r = rccl()?;
    crate::device::rocm_context().ok_or("no ROCm device")?;
    let mine = if rank == 0 {
        let mut id = UniqueId { internal: [0; 128] };
        check(r, unsafe { (r.get_unique_id)(&mut id) }, "ncclGetUniqueId")?;
        Some(id.internal.map(|c| c as u8))
    } else {
        None
    };
    let bytes = share(mine)?;
    init_rccl_from_bytes(group_id, rank, world, bytes)
}

fn init_rccl_from_bytes(
    group_id: u64,
    rank: usize,
    world: usize,
    bytes: [u8; 128],
) -> Result<Arc<RcclComm>, String> {
    let r = rccl()?;
    let id = UniqueId {
        internal: bytes.map(|b| b as c_char),
    };
    let mut comm: Comm = std::ptr::null_mut();
    check(
        r,
        unsafe { (r.comm_init_rank)(&mut comm, world as c_int, id, rank as c_int) },
        "ncclCommInitRank",
    )?;
    let c = Arc::new(RcclComm {
        comm,
        world,
        p2p: None,
    });
    comms().write().unwrap().insert(group_id, c.clone());
    Ok(c)
}

static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many collectives RCCL has run in this process (for tests and logs).
pub fn calls() -> u64 {
    CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Drop the communicator of `group_id`.
pub fn unregister(group_id: u64) {
    comms().write().unwrap().remove(&group_id);
}

fn lookup(attrs: &[u8]) -> Option<Arc<RcclComm>> {
    let gid = u64::from_le_bytes(attrs.get(..8)?.try_into().ok()?);
    comms().read().unwrap().get(&gid).cloned()
}

/// [`try_collective_typed`] for f32 data: every existing caller's path.
#[allow(clippy::too_many_arguments)]
pub fn try_collective(
    ctx: &crate::device::RocmContext,
    base: HipDeviceptr,
    name: &str,
    in_off: usize,
    in_len: usize,
    out_off: usize,
    out_len: usize,
    attrs: &[u8],
) -> bool {
    try_collective_typed(
        ctx,
        base,
        name,
        in_off,
        in_len,
        out_off,
        out_len,
        attrs,
        rlx_ir::DType::F32,
    )
}

/// Run `collective.all_reduce` / `collective.all_gather` on the device when the group has a
/// communicator, with the wire in `dtype` (f32, f16 or bf16: half the bytes of f32 for the two
/// narrow dtypes). `in_len` and `out_len` are in dtype elements; arena offsets stay in f32
/// elements, as the arena is addressed. Returns `false` when the group has no communicator (the
/// caller uses the host path). Panics on an RCCL error: every rank must take the same path, so
/// falling back on one rank alone would hang the others.
#[allow(clippy::too_many_arguments)]
pub fn try_collective_typed(
    ctx: &crate::device::RocmContext,
    base: HipDeviceptr,
    name: &str,
    in_off: usize,
    in_len: usize,
    out_off: usize,
    out_len: usize,
    attrs: &[u8],
    dtype: rlx_ir::DType,
) -> bool {
    let Some(comm) = lookup(attrs) else {
        return false;
    };
    let stream = ctx.default_stream;
    let p2p_mode = crate::p2p_ar::P2pArMode::from_env();
    if let Some(ref p2p) = comm.p2p {
        let op_code = attrs.get(8).copied().unwrap_or(0);
        let n = in_len.min(out_len);
        let is_ar = matches!(
            name,
            "collective.all_reduce" | "collective.reduce_from_parallel"
        );
        let payload_bytes = match (dtype, p2p_mode) {
            (rlx_ir::DType::F32, crate::p2p_ar::P2pArMode::Wht6) => {
                Some(crate::p2p_ar::wht6_slot_bytes(n))
            }
            (rlx_ir::DType::F32, crate::p2p_ar::P2pArMode::Exact) => Some(n.saturating_mul(4)),
            (rlx_ir::DType::BF16, crate::p2p_ar::P2pArMode::Exact) => Some(n.saturating_mul(2)),
            _ => None,
        };
        let p2p_eligible = comm.world == 2
            && is_ar
            && op_code == 0
            && payload_bytes.is_some_and(|b| b <= p2p.slot_bytes());
        if p2p_eligible {
            let in_ptr = base + (in_off * 4) as u64;
            let out_ptr = base + (out_off * 4) as u64;
            let p2p_res = match (dtype, p2p_mode) {
                (rlx_ir::DType::F32, crate::p2p_ar::P2pArMode::Wht6) => {
                    p2p.all_reduce_wht6_f32(stream, in_ptr, out_ptr, n)
                }
                (rlx_ir::DType::F32, crate::p2p_ar::P2pArMode::Exact) => {
                    p2p.all_reduce_f32(stream, in_ptr, out_ptr, n)
                }
                (rlx_ir::DType::BF16, crate::p2p_ar::P2pArMode::Exact) => {
                    p2p.all_reduce_bf16(stream, in_ptr, out_ptr, n)
                }
                _ => unreachable!("p2p_eligible checked above"),
            };
            match p2p_res {
                Ok(()) => {
                    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return true;
                }
                Err(e) => {
                    if comm.comm.is_null() {
                        panic!("rlx-rocm: P2P AllReduce failed: {e}");
                    }
                    if rlx_ir::env::flag("RLX_VERBOSE") {
                        eprintln!("rlx-rocm: P2P AR fallback to RCCL ({e})");
                    }
                }
            }
        } else if comm.comm.is_null() {
            panic!(
                "rlx-rocm: P2P-only communicator cannot execute {name} (dtype={dtype:?}, mode={}, op={op_code}, n={n}, slot_bytes={}); unset RLX_ROCM_P2P_AR to use RCCL",
                p2p_mode.as_str(),
                p2p.slot_bytes()
            );
        }
    }
    if comm.comm.is_null() {
        return false;
    }
    let Ok(r) = rccl() else {
        return false;
    };
    let dt = nccl_dtype(dtype);
    let at = |off: usize| (base + (off * 4) as u64) as *mut c_void;
    let res = match name {
        "collective.all_reduce" | "collective.reduce_from_parallel" => {
            let op = match attrs.get(8).copied().unwrap_or(0) {
                1 => 4, // Mean → ncclAvg
                2 => 2, // ncclMax
                3 => 3, // ncclMin
                _ => 0, // ncclSum
            };
            let n = in_len.min(out_len);
            check(
                r,
                unsafe { (r.all_reduce)(at(in_off), at(out_off), n, dt, op, comm.comm, stream) },
                "ncclAllReduce",
            )
        }
        "collective.all_gather" => {
            if out_len != comm.world * in_len {
                panic!(
                    "rlx-rocm: RCCL all_gather: output {out_len} != {} ranks × {in_len}",
                    comm.world
                );
            }
            // the send block may overlap the output: stage it, in dtype-element bytes
            let bytes = in_len * dtype.size_bytes();
            let staged = crate::hip::HipBuffer::<u8>::alloc_zeros(&ctx.runtime, bytes.max(1))
                .unwrap_or_else(|e| panic!("rlx-rocm: RCCL all_gather staging: {e:?}"));
            unsafe {
                let _ =
                    (ctx.runtime.hip_memcpy_dtod)(staged.ptr, base + (in_off * 4) as u64, bytes);
            }
            check(
                r,
                unsafe {
                    (r.all_gather)(
                        staged.ptr as *const c_void,
                        at(out_off),
                        in_len,
                        dt,
                        comm.comm,
                        stream,
                    )
                },
                "ncclAllGather",
            )
        }
        _ => return false,
    };
    if let Err(e) = res {
        panic!("rlx-rocm: {e}");
    }
    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // No `hipStreamSynchronize` here. RCCL is stream-ordered on `stream`, and every read of
    // the arena goes through a blocking copy on the null stream, which waits for it. The
    // sync used to cost 37 µs a call (Neon-4: 56 µs with it, 19 µs without), and it is
    // illegal on a capturing stream.
    true
}
