//! External quantised-matmul substitution seam for ROCm.
//!
//! `RLX_ROCM_KERNEL_LIBS` (colon-separated `.so` paths) is offered every
//! `Step::DequantMatmulGguf` / `Step::DequantGroupedMatmulGguf` before RLX's own lowering. Two
//! library shapes are accepted, in load order:
//!
//! * the `rlx_mmvq_*` shim (`rlx_mmvq_query` / `rlx_mmvq_quant_matvec`, `rlx_kernel_abi_version
//!   == 1`), handed the `rlx_mmvq_args` v4 struct, exactly as `rlx-cuda`'s seam does;
//! * a raw `kreg_provider_v1` export (the kreg C ABI in `kreg.h`): its `kreg_entry` table is
//!   matched on `(op, quant, dtype_in, dtype_out, rows in [min_rows, max_rows], E ≤ max_E,
//!   N ≤ max_N, K ≤ max_K, arch)`, EXACT entries always, APPROX entries only with
//!   `RLX_ROCM_KERNEL_ALLOW_INEXACT=1`, highest `priority` first; the entry is called
//!   directly with `(entry.ctx, &kreg_request)` — no shim hop.
//!
//! Capture: `RLX_ROCM_KERNEL_CAPTURE=1`, **and always for a direct provider** (its entries
//! launch with `hipLaunchKernelGGL` on the request's stream), means enqueue-only: no drain
//! before the call, so the launches are real nodes of a `hipGraph` the caller is recording.
//! With the shim and capture off, the stream is drained first, because a provider that binds
//! its own context needs this stream's work finished before it reads the arena.
//!
//! Nothing here changes behaviour unless the env var is set.

use crate::device::RocmContext;
use crate::hip::{HipBuffer, HipStream};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

// ---------------------------------------------------------------- shim ABI

/// `rlx_mmvq_args` — byte-for-byte the C struct in the shim; offsets are bytes into one arena.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmvqArgs {
    pub abi_version: u32,
    /// 1 = GEMV m==1, 2 = GEMV m 2..=4, 3 = GEMM m>4, 4 = MoE grouped.
    pub op: u32,
    pub scheme: u32,
    pub ggml_type: u32,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub x_byte_off: u64,
    pub w_byte_off: u64,
    pub out_byte_off: u64,
    pub x_row_stride: u64,
    pub out_row_stride: u64,
    pub device: i32,
    pub flags: u32,
    pub stream: *mut c_void,
    pub idx_byte_off: u64,
    pub num_experts: u64,
    pub n_used: u64,
    pub arena_bytes: u64,
    pub s_byte_off: u64,
    pub aux_byte_off: u64,
    pub dtype_in: u32,
    pub dtype_out: u32,
    pub ids_i32: u32,
    pub pad_: u32,
}

#[repr(C)]
struct MmvqCaps {
    numerics: u32,
    max_m: u32,
    tag: [u8; 64],
}

type QueryFn = unsafe extern "C" fn(u32, *const MmvqArgs, *mut MmvqCaps) -> i32;
type RunFn = unsafe extern "C" fn(*const MmvqArgs, *mut f32) -> i32;

// ---------------------------------------------------------------- kreg ABI

pub const KREG_ABI_VERSION: u32 = 1;
const KREG_ANY: u32 = 0xFFFF_FFFF;
const KREG_REQ_ALLOW_APPROX: u32 = 0x1;
const KREG_REQ_IDS_F32: u32 = 0x8;

pub const KREG_OP_QGEMV: u32 = 1;
pub const KREG_OP_QGEMM: u32 = 2;
pub const KREG_OP_FUSED_DEQUANT_GEMV: u32 = 6;
/// What `libkreg_gqa_attn_rdna4-gfx1201.so` registers its fused decode attention under
/// (`max_rows = 1`, one row a launch). Not a matmul op: `max_rows()` must ignore it.
pub const KREG_OP_FUSED_GQA_ATTN: u32 = 7;

pub const KREG_DT_F32: u32 = 1;
pub const KREG_DT_BF16: u32 = 2;
pub const KREG_DT_F16: u32 = 3;

pub const KREG_Q_Q4_0: u32 = 4;
pub const KREG_Q_Q4_K: u32 = 5;
pub const KREG_Q_Q6_K: u32 = 6;
pub const KREG_Q_Q8_0: u32 = 7;
pub const KREG_Q_NVFP4: u32 = 8;
pub const KREG_Q_MXFP8: u32 = 9;

const KREG_NUM_EXACT: u32 = 0;
#[cfg(test)]
const KREG_NUM_APPROX: u32 = 1;

/// `kreg_status` values the seam reacts to by name: `KREG_OK`, `KREG_ENOSYS` (the entry's op
/// is not implemented) and `KREG_EUNSUPPORTED` (implemented, but not for this device/shape).
const KREG_OK: u32 = 0;
const KREG_ENOSYS: u32 = 2;
const KREG_EUNSUPPORTED: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KregShape {
    pub e: u64,
    pub n: u64,
    pub k: u64,
    pub rows: u64,
    pub n_used: u64,
}

#[repr(C)]
pub struct KregRequest {
    pub abi_version: u32,
    pub op: u32,
    pub quant: u32,
    pub dtype_in: u32,
    pub dtype_out: u32,
    pub flags: u32,
    pub shape: KregShape,
    pub a: *const c_void,
    pub a_off: u64,
    pub w: *const c_void,
    pub w_off: u64,
    pub s: *const c_void,
    pub s_off: u64,
    pub ids: *const c_void,
    pub ids_off: u64,
    pub c: *mut c_void,
    pub c_off: u64,
    pub stream: *mut c_void,
    pub device: i32,
    pub pad_: u32,
    pub aux: *const c_void,
}

pub type KregKernelFn = unsafe extern "C" fn(*mut c_void, *const KregRequest) -> u32;

#[repr(C)]
pub struct KregEntry {
    pub op: u32,
    pub quant: u32,
    pub dtype_in: u32,
    pub dtype_out: u32,
    pub arch: *const c_char,
    pub min_rows: u64,
    pub max_e: u64,
    pub max_rows: u64,
    pub max_n: u64,
    pub max_k: u64,
    pub symbol: *const c_char,
    pub fun: KregKernelFn,
    pub ctx: *mut c_void,
    pub numeric: u32,
    pub priority: i32,
}

#[repr(C)]
pub struct KregProviderV1 {
    pub abi_version: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub arch: *const c_char,
    pub n_entries: u32,
    pub entries: *const KregEntry,
    pub imp: *mut c_void,
    pub release: *const c_void,
}

// ---------------------------------------------------------------- registry

struct Provider {
    path: String,
    kind: ProviderKind,
}

enum ProviderKind {
    Shim { query: QueryFn, run: RunFn },
    /// A raw `*const KregProviderV1`, carried as `usize` (raw pointers are not `Send`).
    Direct { provider: usize, w13_situ: Option<W13SituFn> },
}

type W13SituFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    u64,
    u64,
    u64,
    u64,
    u64,
    f32,
    f32,
    i32,
    u32,
    u32,
    u32,
) -> i32;

unsafe impl Send for Provider {}
unsafe impl Sync for Provider {}

pub struct Registry {
    providers: Vec<Provider>,
    any_direct: bool,
    allow_inexact: bool,
}

/// How many steps an external provider has run (for receipts/logs).
pub static SERVED: AtomicU64 = AtomicU64::new(0);

fn registry() -> Option<&'static Registry> {
    static REG: LazyLock<Registry> = LazyLock::new(|| {
        let libs = rlx_ir::env::var("RLX_ROCM_KERNEL_LIBS").unwrap_or_default();
        let mut providers = Vec::new();
        let mut any_direct = false;
        for path in libs.split(':').filter(|p| !p.is_empty()) {
            let c = std::ffi::CString::new(path).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if h.is_null() {
                eprintln!("[rlx-kreg] dlopen {path} failed");
                continue;
            }
            // The shim first: an explicit query/run pair at ABI 1.
            let q = unsafe { dlsym(h, c"rlx_mmvq_query".as_ptr()) };
            let r = unsafe { dlsym(h, c"rlx_mmvq_quant_matvec".as_ptr()) };
            let v = unsafe { dlsym(h, c"rlx_kernel_abi_version".as_ptr()) } as *const u32;
            let v = if v.is_null() { 0 } else { unsafe { *v } };
            if !q.is_null() && !r.is_null() && v == 1 {
                providers.push(Provider {
                    path: path.to_string(),
                    kind: ProviderKind::Shim {
                        query: unsafe { std::mem::transmute::<*mut c_void, QueryFn>(q) },
                        run: unsafe { std::mem::transmute::<*mut c_void, RunFn>(r) },
                    },
                });
                continue;
            }
            // Otherwise a raw kreg provider.
            let p = unsafe { dlsym(h, c"kreg_provider_v1".as_ptr()) } as *const KregProviderV1;
            if p.is_null() {
                eprintln!("[rlx-kreg] {path}: neither an rlx_mmvq shim nor kreg_provider_v1");
                continue;
            }
            let prov = unsafe { &*p };
            let abi = prov.abi_version;
            let arch = cstr(prov.arch);
            if abi != KREG_ABI_VERSION {
                eprintln!("[rlx-kreg] {path}: kreg abi {abi}, want {KREG_ABI_VERSION}");
            } else if !arch_matches(&arch) {
                eprintln!("[rlx-kreg] {path}: built for {arch:?}, not this device");
            } else if prov.entries.is_null() || prov.n_entries == 0 {
                eprintln!("[rlx-kreg] {path}: no entries");
            } else {
                eprintln!(
                    "[rlx-kreg] {} {} ({} {}) {} entries",
                    cstr(prov.name),
                    cstr(prov.version),
                    arch,
                    path,
                    prov.n_entries
                );
                let w13_situ = {
                    let sym = unsafe { dlsym(h, c"kreg_nvfp4_w13_situ_launch".as_ptr()) };
                    (!sym.is_null())
                        .then(|| unsafe { std::mem::transmute::<*mut c_void, W13SituFn>(sym) })
                };
                any_direct = true;
                providers.push(Provider {
                    path: path.to_string(),
                    kind: ProviderKind::Direct { provider: p as usize, w13_situ },
                });
            }
        }
        if !providers.is_empty() {
            let names: Vec<&str> = providers.iter().map(|p| p.path.as_str()).collect();
            eprintln!("[rlx-kreg] {} kernel lib(s): {}", providers.len(), names.join(":"));
        }
        Registry {
            providers,
            any_direct,
            allow_inexact: rlx_ir::env::flag("RLX_ROCM_KERNEL_ALLOW_INEXACT"),
        }
    });
    (!REG.providers.is_empty()).then_some(&REG)
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn arch_matches(arch: &str) -> bool {
    arch.is_empty() || arch == "*" || arch == "gfx1201"
}

/// Whether any external library is loaded (the seam's on/off switch).
pub fn enabled() -> bool {
    !rlx_ir::env::var("RLX_ROCM_KERNEL_LIBS").unwrap_or_default().is_empty()
}

static CAPTURE_FLAG: LazyLock<bool> = LazyLock::new(|| rlx_ir::env::flag("RLX_ROCM_KERNEL_CAPTURE"));

/// Whether the seam's steps are capture-safe: named by `RLX_ROCM_KERNEL_CAPTURE=1`, or implied
/// by a direct kreg provider, whose entries enqueue on the request's stream by contract.
pub fn capture_mode() -> bool {
    if *CAPTURE_FLAG {
        return true;
    }
    registry().is_some_and(|r| r.any_direct)
}

/// Largest row count the loaded providers accept, taken from their own entry tables
/// (`max_rows`, where 0 means unbounded).
///
/// The capture-safety gate used a hard-coded 16, which was the providers' old bound: a
/// grouped step of `seq * tk` rows (72 at `seq` 9) fell past it to the host-staged path, which
/// syncs and reads ids back, so no hipGraph could hold the verify pass. The bound belongs to
/// the provider, so it is read from there; 16 stays the answer when only a shim is loaded,
/// because nothing states a wider one.
pub fn max_rows() -> usize {
    let Some(reg) = registry() else {
        return 16;
    };
    let tables: Vec<&[KregEntry]> = reg
        .providers
        .iter()
        .filter_map(|p| {
            let ProviderKind::Direct { provider, .. } = p.kind else {
                return None;
            };
            let prov = unsafe { &*(provider as *const KregProviderV1) };
            if prov.entries.is_null() || prov.n_entries == 0 {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts(prov.entries, prov.n_entries as usize) })
        })
        .collect();
    matmul_max_rows(tables).unwrap_or(16)
}

/// The `kreg_op` values a quantised-matmul step may be served under. `max_rows()` is the
/// capture gate for exactly those steps, so only an entry claiming one of them may lower it.
const MATMUL_OPS: [u32; 3] = [
    KREG_OP_FUSED_DEQUANT_GEMV,
    KREG_OP_QGEMV,
    KREG_OP_QGEMM,
];

/// The capture gate's row ceiling from the loaded direct providers' entry tables.
///
/// Only entries that can serve a quantised-matmul step count ([`MATMUL_OPS`]). A provider
/// loaded for another op says nothing about matmuls: `libkreg_gqa_attn_rdna4-gfx1201.so`
/// serves the fused decode attention at `KREG_OP_FUSED_GQA_ATTN` with `max_rows = 1`, and
/// counting it dropped the gate below the 72-row grouped verify step, sending 385 of 1499
/// verify matmuls down the eager host-staged path (140.05 → 121.90 tok/s). A provider with
/// no matmul entry is skipped; `None` (no matmul provider loaded at all) leaves the
/// historical 16 to the caller.
fn matmul_max_rows<'a, I>(tables: I) -> Option<usize>
where
    I: IntoIterator<Item = &'a [KregEntry]>,
{
    let mut ceiling = usize::MAX;
    let mut saw_matmul = false;
    for entries in tables {
        // A matmul provider's own bound is its widest matmul entry (`max_rows == 0` means
        // unbounded, so it never narrows the bound); the gate must satisfy every provider
        // that could serve the step, so the smallest of those wins.
        let mut widest = 0usize;
        let mut has_matmul = false;
        for e in entries {
            if !MATMUL_OPS.contains(&e.op) {
                continue;
            }
            has_matmul = true;
            widest = widest.max(e.max_rows as usize);
        }
        if !has_matmul {
            continue;
        }
        saw_matmul = true;
        if widest > 0 {
            ceiling = ceiling.min(widest);
        }
    }
    saw_matmul.then_some(ceiling)
}

/// The RLX GGUF scheme id as a `kreg_quant`. `None` for a scheme no kreg provider here serves.
fn scheme_to_quant(scheme_id: u32) -> Option<u32> {
    match scheme_id {
        0 => Some(KREG_Q_Q4_K),
        2 => Some(KREG_Q_Q6_K),
        11 => Some(KREG_Q_NVFP4),
        20 => Some(KREG_Q_Q8_0),
        _ => None,
    }
}

/// The `kreg_op`s a quantised-matmul step is offered, **in the order it is tried**.
///
/// A step asks for `QGEMM` first only when it is a prompt: a grouped step's pairs
/// (`rows * n_used`) must exceed the verify pass's 128-pair ceiling, and a dense one must exceed
/// the mtile kernels' 16 rows. The DFlash2 verify pass sends 72 grouped rows with `n_used = 1`
/// (72 pairs), whose measured shape is the **single-kernel** 2-row form: asking for `QGEMM`
/// there let a tiled path claim it, which was 2 kernels a step — +96 hipGraph nodes and −5.7 %
/// decode tok/s (Neon-16o). Decode and verify therefore keep the GEMV order they were measured
/// in, and only a real prompt moves.
pub fn quant_ops(shape: &KregShape, is_moe: bool) -> [u32; 3] {
    let total_pairs = shape
        .rows
        .saturating_mul(if is_moe { shape.n_used.max(1) } else { 1 });
    let use_qgemm_first = if is_moe { total_pairs > 128 } else { shape.rows > 16 };
    if use_qgemm_first {
        [KREG_OP_QGEMM, KREG_OP_FUSED_DEQUANT_GEMV, KREG_OP_QGEMV]
    } else {
        [KREG_OP_FUSED_DEQUANT_GEMV, KREG_OP_QGEMV, KREG_OP_QGEMM]
    }
}

/// Would a loaded **direct** provider serve this step, i.e. accept one of [`quant_ops`] for this
/// shape? A shim is deliberately not counted: it may drain the stream before it binds its own
/// context, which no capture can hold.
pub fn wmma8_active() -> bool {
    registry().map(|r| r.allow_inexact).unwrap_or(false)
        && rlx_ir::env::var("KREG_RDNA4_WMMA").as_deref() != Some("0")
}

/// Pre-warm all loaded direct `kreg` providers once per HIP context during `compile`/`bind`:
/// triggers lazy HIP fatbin loading and, when `ALLOW_INEXACT=1`, runs each provider's
/// `wmma_probe` before the first timed forward.
pub fn prewarm(ctx: &Arc<RocmContext>) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    if !enabled() {
        return;
    }
    static WARMED: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    let set = WARMED.get_or_init(|| Mutex::new(HashSet::new()));
    let key = ctx.ctx as usize;
    if set.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
        return;
    }
    let Some(reg) = registry() else {
        return;
    };
    if let Ok(buf) = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, 65536) {
        let base = buf.ptr as *const c_void;
        for p in &reg.providers {
            let ProviderKind::Direct { provider, .. } = p.kind else {
                continue;
            };
            let prov = unsafe { &*(provider as *const KregProviderV1) };
            if prov.entries.is_null() || prov.n_entries == 0 {
                continue;
            }
            let entries = unsafe { std::slice::from_raw_parts(prov.entries, prov.n_entries as usize) };
            let mut quants: Vec<u32> = entries
                .iter()
                .filter(|e| MATMUL_OPS.contains(&e.op) && e.quant != KREG_ANY)
                .map(|e| e.quant)
                .collect();
            quants.sort_unstable();
            quants.dedup();
            for q in quants {
                let mut launched = false;
                if reg.allow_inexact {
                    let shape = KregShape { e: 0, n: 64, k: 64, rows: 33, n_used: 0 };
                    let cands = matching_entries_dt(
                        entries,
                        KREG_OP_QGEMM,
                        q,
                        &shape,
                        true,
                        KREG_DT_F32,
                        KREG_DT_F32,
                    );
                    if !cands.is_empty() {
                        let req = KregRequest {
                            abi_version: KREG_ABI_VERSION,
                            op: KREG_OP_QGEMM,
                            quant: q,
                            dtype_in: KREG_DT_F32,
                            dtype_out: KREG_DT_F32,
                            flags: KREG_REQ_ALLOW_APPROX,
                            shape,
                            a: base,
                            a_off: 0,
                            w: base,
                            w_off: 16384,
                            s: std::ptr::null(),
                            s_off: 0,
                            ids: std::ptr::null(),
                            ids_off: 0,
                            c: base as *mut c_void,
                            c_off: 32768,
                            stream: ctx.default_stream,
                            device: -1,
                            pad_: 0,
                            aux: std::ptr::null(),
                        };
                        let (st, _) = run_candidates(&cands, |e| unsafe { (e.fun)(e.ctx, &req) });
                        launched = st == KREG_OK;
                    }
                }
                if !launched {
                    let shape = KregShape { e: 0, n: 64, k: 64, rows: 1, n_used: 0 };
                    for op in [KREG_OP_FUSED_DEQUANT_GEMV, KREG_OP_QGEMV, KREG_OP_QGEMM] {
                        let cands = matching_entries_dt(
                            entries,
                            op,
                            q,
                            &shape,
                            reg.allow_inexact,
                            KREG_DT_F32,
                            KREG_DT_F32,
                        );
                        if cands.is_empty() {
                            continue;
                        }
                        let req = KregRequest {
                            abi_version: KREG_ABI_VERSION,
                            op,
                            quant: q,
                            dtype_in: KREG_DT_F32,
                            dtype_out: KREG_DT_F32,
                            flags: if reg.allow_inexact { KREG_REQ_ALLOW_APPROX } else { 0 },
                            shape,
                            a: base,
                            a_off: 0,
                            w: base,
                            w_off: 16384,
                            s: std::ptr::null(),
                            s_off: 0,
                            ids: std::ptr::null(),
                            ids_off: 0,
                            c: base as *mut c_void,
                            c_off: 32768,
                            stream: ctx.default_stream,
                            device: -1,
                            pad_: 0,
                            aux: std::ptr::null(),
                        };
                        let (st, _) = run_candidates(&cands, |e| unsafe { (e.fun)(e.ctx, &req) });
                        if st == KREG_OK {
                            break;
                        }
                    }
                }
            }
        }
        unsafe {
            let _ = (ctx.runtime.hip_stream_sync)(ctx.default_stream);
        }
    }
    set.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
}

pub fn has_w13_situ() -> bool {
    registry()
        .map(|r| {
            r.providers
                .iter()
                .any(|p| matches!(p.kind, ProviderKind::Direct { w13_situ: Some(_), .. }))
        })
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn try_moe_w13_situ_f16(
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    rows: u32,
    inter: u32,
    k: u32,
    num_experts: u32,
    n_used: u32,
    gate_cap: f32,
    up_cap: f32,
    round_bf16: i32,
    has_scale: bool,
    x_byte_off: u64,
    w_byte_off: u64,
    idx_byte_off: u64,
    scale_byte_off: u64,
    out_byte_off: u64,
) -> bool {
    let Some(reg) = registry() else { return false };
    if !reg.allow_inexact {
        return false;
    }
    let base = buffer.ptr;
    let w13_s = if has_scale {
        (base + scale_byte_off) as *const f32
    } else {
        std::ptr::null()
    };
    let flags = KREG_REQ_ALLOW_APPROX | KREG_REQ_IDS_F32;
    for p in &reg.providers {
        if let ProviderKind::Direct { w13_situ: Some(f), .. } = p.kind {
            let rc = unsafe {
                f(
                    stream,
                    (base + w_byte_off) as *const c_void,
                    (base + x_byte_off) as *const c_void,
                    (base + idx_byte_off) as *const c_void,
                    w13_s,
                    (base + out_byte_off) as *mut c_void,
                    inter as u64,
                    k as u64,
                    rows as u64,
                    n_used as u64,
                    num_experts as u64,
                    gate_cap,
                    up_cap,
                    round_bf16,
                    KREG_DT_F32,
                    KREG_DT_F16,
                    flags,
                )
            };
            if rc == 0 {
                SERVED.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
    }
    false
}

pub fn direct_serves(
    quant: Option<u32>,
    shape: &KregShape,
    is_moe: bool,
    allow_inexact: bool,
) -> bool {
    direct_serves_dt(quant, shape, is_moe, allow_inexact, KREG_DT_F32, KREG_DT_F32)
}

pub fn direct_serves_dt(
    quant: Option<u32>,
    shape: &KregShape,
    is_moe: bool,
    allow_inexact: bool,
    dtype_in: u32,
    dtype_out: u32,
) -> bool {
    let Some(reg) = registry() else { return false };
    let Some(q) = quant else { return false };
    reg.providers.iter().any(|p| {
        let ProviderKind::Direct { provider, .. } = p.kind else {
            return false;
        };
        let prov = unsafe { &*(provider as *const KregProviderV1) };
        if prov.entries.is_null() || prov.n_entries == 0 {
            return false;
        }
        let entries = unsafe { std::slice::from_raw_parts(prov.entries, prov.n_entries as usize) };
        quant_ops(shape, is_moe).iter().any(|&op| {
            !matching_entries_dt(entries, op, q, shape, allow_inexact, dtype_in, dtype_out)
                .is_empty()
        })
    })
}

pub fn serves_quant_step(
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    num_experts: u32,
    n_used: u32,
) -> bool {
    serves_quant_step_dt(m, n, k, scheme_id, num_experts, n_used, KREG_DT_F32, KREG_DT_F32)
}

#[allow(clippy::too_many_arguments)]
pub fn serves_quant_step_dt(
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    num_experts: u32,
    n_used: u32,
    dtype_in: u32,
    dtype_out: u32,
) -> bool {
    let is_moe = num_experts > 1;
    let shape = KregShape {
        e: if is_moe { num_experts as u64 } else { 0 },
        n: n as u64,
        k: k as u64,
        rows: m as u64,
        n_used: if is_moe { n_used.max(1) as u64 } else { 0 },
    };
    let allow = registry().map(|r| r.allow_inexact).unwrap_or(false);
    direct_serves_dt(scheme_to_quant(scheme_id), &shape, is_moe, allow, dtype_in, dtype_out)
}

/// Offer one quantised matmul (`DequantMatmulGguf`) to the loaded libraries.
#[allow(clippy::too_many_arguments)]
pub fn try_quant_matmul(
    ctx: &Arc<RocmContext>,
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    out_byte_off: u64,
) -> bool {
    try_grouped_dt(
        ctx, stream, buffer, m, n, k, scheme_id, x_byte_off, w_byte_off, 0, out_byte_off, 0, 1,
        KREG_DT_F32, KREG_DT_F32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_quant_matmul_dt(
    ctx: &Arc<RocmContext>,
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    out_byte_off: u64,
    dtype_in: u32,
    dtype_out: u32,
) -> bool {
    try_grouped_dt(
        ctx, stream, buffer, m, n, k, scheme_id, x_byte_off, w_byte_off, 0, out_byte_off, 0, 1,
        dtype_in, dtype_out,
    )
}

/// Offer one grouped MoE step (`DequantGroupedMatmulGguf`): `ids` is the arena's f32 expert-id
/// table, one id per row, which is what `KREG_REQ_IDS_F32` declares.
#[allow(clippy::too_many_arguments)]
pub fn try_grouped(
    ctx: &Arc<RocmContext>,
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    idx_byte_off: u64,
    out_byte_off: u64,
    num_experts: u32,
    n_used: u32,
) -> bool {
    try_grouped_dt(
        ctx, stream, buffer, m, n, k, scheme_id, x_byte_off, w_byte_off, idx_byte_off,
        out_byte_off, num_experts, n_used, KREG_DT_F32, KREG_DT_F32,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn try_grouped_dt(
    ctx: &Arc<RocmContext>,
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    idx_byte_off: u64,
    out_byte_off: u64,
    num_experts: u32,
    n_used: u32,
    dtype_in: u32,
    dtype_out: u32,
) -> bool {
    let Some(reg) = registry() else { return false };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let is_moe = num_experts > 1;
    let shim_op = if is_moe {
        4
    } else if m == 1 {
        1
    } else if m <= 4 {
        2
    } else {
        3
    };
    let shim_args = MmvqArgs {
        abi_version: 4,
        op: shim_op,
        scheme: scheme_id,
        ggml_type: u32::MAX,
        m: m as u64,
        n: n as u64,
        k: k as u64,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        x_row_stride: k as u64 * 4,
        out_row_stride: n as u64 * 4,
        device: -1,
        flags: if reg.allow_inexact { 1 } else { 0 },
        stream,
        idx_byte_off,
        num_experts: num_experts as u64,
        n_used: n_used as u64,
        arena_bytes: (buffer.len * 4) as u64,
        s_byte_off: 0,
        aux_byte_off: 0,
        dtype_in: 1,
        dtype_out: 1,
        ids_i32: 0,
        pad_: 0,
    };

    let quant = scheme_to_quant(scheme_id);
    let shape = KregShape {
        e: if is_moe { num_experts as u64 } else { 0 },
        n: n as u64,
        k: k as u64,
        rows: m as u64,
        n_used: if is_moe { n_used.max(1) as u64 } else { 0 },
    };

    // Capture contract: a direct provider enqueues on this stream, so no drain is needed and
    // a drain is illegal while recording. The shim path drains unless capture mode is on.
    if !capture_mode() {
        unsafe {
            let _ = (ctx.runtime.hip_stream_sync)(stream);
        }
    }

    for p in &reg.providers {
        match &p.kind {
            ProviderKind::Shim { query, run } => {
                let mut caps = MmvqCaps { numerics: 0, max_m: 0, tag: [0; 64] };
                let q = unsafe { (query)(shim_args.abi_version, &shim_args, &mut caps) };
                if q != 0 {
                    continue;
                }
                if caps.numerics != 0 && !reg.allow_inexact {
                    continue;
                }
                let base = buffer.ptr as *mut f32;
                let r = unsafe { (run)(&shim_args, base) };
                if r == 0 {
                    SERVED.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            }
            ProviderKind::Direct { provider, .. } => {
                let Some(q) = quant else { continue };
                let prov = unsafe { &*((*provider) as *const KregProviderV1) };
                if prov.entries.is_null() || prov.n_entries == 0 {
                    continue;
                }
                let entries =
                    unsafe { std::slice::from_raw_parts(prov.entries, prov.n_entries as usize) };
                for op in quant_ops(&shape, is_moe) {
                    let candidates = matching_entries_dt(
                        entries, op, q, &shape, reg.allow_inexact, dtype_in, dtype_out,
                    );
                    let mut flags = 0u32;
                    if reg.allow_inexact {
                        flags |= KREG_REQ_ALLOW_APPROX;
                    }
                    if is_moe {
                        flags |= KREG_REQ_IDS_F32;
                    }
                    let base = buffer.ptr as *const c_void;
                    let req = KregRequest {
                        abi_version: KREG_ABI_VERSION,
                        op,
                        quant: q,
                        dtype_in,
                        dtype_out,
                        flags,
                        shape,
                        a: base,
                        a_off: x_byte_off,
                        w: base,
                        w_off: w_byte_off,
                        s: std::ptr::null(),
                        s_off: 0,
                        ids: if is_moe { base } else { std::ptr::null() },
                        ids_off: if is_moe { idx_byte_off } else { 0 },
                        c: base as *mut c_void,
                        c_off: out_byte_off,
                        stream,
                        device: -1,
                        pad_: 0,
                        aux: std::ptr::null(),
                    };
                    let (st, tried) = run_candidates(&candidates, |entry| unsafe {
                        (entry.fun)(entry.ctx, &req)
                    });
                    if st == KREG_OK {
                        SERVED.fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    let _ = tried; // every refusal was already reported below
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod ops_order_tests {
    use super::*;

    fn shape(rows: u64, n_used: u64) -> KregShape {
        KregShape { e: 0, n: 2304, k: 2304, rows, n_used }
    }

    /// The DFlash2 verify pass routes 72 grouped rows with `n_used = 1`. Its measured shape is
    /// the single-kernel 2-row form, so `QGEMM` must NOT be asked first: asking for it let the
    /// tiled arm claim the step, which was 2 kernels a step (+96 hipGraph nodes, −5.7 % decode
    /// tok/s, Neon-16o).
    #[test]
    fn a_verify_step_asks_for_the_gemv_first() {
        assert_eq!(quant_ops(&shape(72, 1), true)[0], KREG_OP_FUSED_DEQUANT_GEMV);
        // …and the same holds at the 128-pair ceiling itself.
        assert_eq!(quant_ops(&shape(128, 1), true)[0], KREG_OP_FUSED_DEQUANT_GEMV);
        // A decode row and a verify pass (<= 16 rows, dense) keep the GEMV order too.
        assert_eq!(quant_ops(&shape(1, 0), false)[0], KREG_OP_FUSED_DEQUANT_GEMV);
        assert_eq!(quant_ops(&shape(9, 0), false)[0], KREG_OP_FUSED_DEQUANT_GEMV);
    }

    /// Three arms of one provider claim the same prompt — WMMA (220), tiled exact (210), the
    /// 2-row/ bithack form (200) — and the first two decline at run time. The step must be
    /// served by 200, not dropped out of the provider: `Neon-16p` hit `run.rs:3127`
    /// ("none claims scheme 11") because only the head of the table was tried.
    #[test]
    fn a_declining_arm_falls_through_to_the_next_priority() {
        const fn entry(prio: i32, sym: *const c_char) -> KregEntry {
            KregEntry {
                op: KREG_OP_QGEMM,
                quant: KREG_Q_NVFP4,
                dtype_in: KREG_DT_F32,
                dtype_out: KREG_DT_F32,
                arch: c"gfx1201".as_ptr(),
                min_rows: 17,
                max_e: 0,
                max_rows: 4096,
                max_n: 0,
                max_k: 0,
                symbol: sym,
                fun: never_called,
                ctx: std::ptr::null_mut(),
                numeric: KREG_NUM_APPROX,
                priority: prio,
            }
        }
        let wmma = entry(220, c"wmma".as_ptr());
        let tiled = entry(210, c"tiled".as_ptr());
        let exact = entry(200, c"exact".as_ptr());
        let table = [exact, wmma, tiled]; // deliberately not in table order
        let shape = KregShape { e: 0, n: 2304, k: 2304, rows: 512, n_used: 0 };

        let cands = matching_entries(&table, KREG_OP_QGEMM, KREG_Q_NVFP4, &shape, true);
        let order: Vec<String> = cands.iter().map(|e| cstr(e.symbol)).collect();
        assert_eq!(order, ["wmma", "tiled", "exact"], "priority DESC, table order on a tie");

        // The two fast arms decline; the step must still be served.
        let mut seen: Vec<String> = Vec::new();
        let (st, tried) = run_candidates(&cands, |e| {
            let name = cstr(e.symbol);
            let name_is_exact = name == "exact";
            seen.push(name);
            if name_is_exact { KREG_OK } else { KREG_EUNSUPPORTED }
        });
        assert_eq!(st, 0, "the last arm served the step");
        assert_eq!(tried, 3);
        assert_eq!(seen, ["wmma", "tiled", "exact"]);

        // …and with the head succeeding, nothing else is called.
        let mut calls = 0usize;
        let (st, tried) = run_candidates(&cands, |e| {
            calls += 1;
            if cstr(e.symbol) == "wmma" { KREG_OK } else { KREG_EUNSUPPORTED }
        });
        assert_eq!((st, tried, calls), (0, 1, 1));
    }

    extern "C" fn never_called(_ctx: *mut c_void, _req: *const KregRequest) -> u32 {
        7
    }

    /// A prompt asks for `QGEMM` first: grouped past 128 pairs, dense past the mtile kernel's
    /// 16 rows.
    #[test]
    fn a_prompt_asks_for_the_gemm_first() {
        // 512 rows x topk 8 = 4096 pairs.
        assert_eq!(quant_ops(&shape(512, 8), true)[0], KREG_OP_QGEMM);
        // One pair past the ceiling already moves.
        assert_eq!(quant_ops(&shape(129, 1), true)[0], KREG_OP_QGEMM);
        // Dense: 17 rows is the first prompt-shaped call.
        assert_eq!(quant_ops(&shape(17, 0), false)[0], KREG_OP_QGEMM);
        assert_eq!(quant_ops(&shape(16, 0), false)[0], KREG_OP_FUSED_DEQUANT_GEMV);
    }
}

/// Does this entry claim `(op, quant, shape)`? EXACT always, APPROX only when allowed, rows
/// inside `[min_rows, max_rows]`, `E`/`N`/`K` inside their maxima (0 = unbounded), arch
/// matching or any.
#[allow(dead_code)]
fn entry_matches(
    e: &KregEntry,
    op: u32,
    quant: u32,
    shape: &KregShape,
    allow_inexact: bool,
) -> bool {
    entry_matches_dt(e, op, quant, shape, allow_inexact, KREG_DT_F32, KREG_DT_F32)
}

fn entry_matches_dt(
    e: &KregEntry,
    op: u32,
    quant: u32,
    shape: &KregShape,
    allow_inexact: bool,
    dtype_in: u32,
    dtype_out: u32,
) -> bool {
    if e.op != op {
        return false;
    }
    if e.quant != KREG_ANY && e.quant != quant {
        return false;
    }
    if e.dtype_in != KREG_ANY && e.dtype_in != dtype_in {
        return false;
    }
    if e.dtype_out != KREG_ANY && e.dtype_out != dtype_out {
        return false;
    }
    if !arch_matches(&cstr(e.arch)) {
        return false;
    }
    if e.numeric != KREG_NUM_EXACT && !allow_inexact {
        return false;
    }
    if shape.rows < e.min_rows {
        return false;
    }
    if e.max_rows != 0 && shape.rows > e.max_rows {
        return false;
    }
    if e.max_e != 0 && shape.e > e.max_e {
        return false;
    }
    if e.max_n != 0 && shape.n > e.max_n {
        return false;
    }
    if e.max_k != 0 && shape.k > e.max_k {
        return false;
    }
    true
}

/// Every entry that claims `(op, quant, shape)`, in the order they must be tried: highest
/// `priority` first, then the tighter `max_rows`, then table order (a stable sort).
///
/// Several entries of one provider can claim the same shape — the WMMA arm (220), the tiled
/// exact arm (210/205) and the bithack/2-row arms (200) all claim a prompt's `QGEMM` — and an
/// arm may decline at run time (`KREG_EUNSUPPORTED`: no device-proved fragment map, or
/// `KREG_RDNA4_WMMA=0`). The caller walks this list rather than taking only the best.
#[allow(dead_code)]
fn matching_entries<'a>(
    entries: &'a [KregEntry],
    op: u32,
    quant: u32,
    shape: &KregShape,
    allow_inexact: bool,
) -> Vec<&'a KregEntry> {
    matching_entries_dt(entries, op, quant, shape, allow_inexact, KREG_DT_F32, KREG_DT_F32)
}

fn matching_entries_dt<'a>(
    entries: &'a [KregEntry],
    op: u32,
    quant: u32,
    shape: &KregShape,
    allow_inexact: bool,
    dtype_in: u32,
    dtype_out: u32,
) -> Vec<&'a KregEntry> {
    let mut out: Vec<&KregEntry> = entries
        .iter()
        .filter(|e| entry_matches_dt(e, op, quant, shape, allow_inexact, dtype_in, dtype_out))
        .collect();
    let tighter = |x: u64| if x == 0 { u64::MAX } else { x };
    out.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(tighter(b.max_rows).cmp(&tighter(a.max_rows)))
    });
    out
}

/// Call the candidates in order until one returns `KREG_OK`. `KREG_ENOSYS`/`KREG_EUNSUPPORTED`
/// from one arm are a fall-through, not the answer: a provider's WMMA arm can decline while its
/// exact arm serves the same shape. Any other status is reported and also falls through (the
/// next arm has a different kernel, so it can still be right), which is what the loop did per
/// entry before; what changed is that there IS a next entry now.
fn run_candidates(candidates: &[&KregEntry], mut call: impl FnMut(&KregEntry) -> u32) -> (u32, usize) {
    let mut tried = 0usize;
    let mut last = KREG_ENOSYS;
    for entry in candidates {
        tried += 1;
        last = call(entry);
        if last == KREG_OK {
            return (0, tried);
        }
        if last != KREG_EUNSUPPORTED && last != KREG_ENOSYS {
            eprintln!(
                "[rlx-kreg] {} status {last} on op {}",
                cstr(entry.symbol),
                entry.op
            );
        }
    }
    (last, tried)
}



#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn entry_never_called(_: *mut c_void, _: *const KregRequest) -> u32 {
        7 // kreg status "not implemented": the tables below are only read.
    }

    fn entry(op: u32, max_rows: u64) -> KregEntry {
        KregEntry {
            op,
            quant: KREG_ANY,
            dtype_in: KREG_ANY,
            dtype_out: KREG_ANY,
            arch: c"gfx1201".as_ptr(),
            min_rows: 0,
            max_e: 0,
            max_rows,
            max_n: 0,
            max_k: 0,
            symbol: c"test_entry".as_ptr(),
            fun: entry_never_called,
            ctx: std::ptr::null_mut(),
            numeric: KREG_NUM_EXACT,
            priority: 200,
        }
    }

    /// The rule 3d-9 replaced: each provider's widest entry (any op), smallest across
    /// providers wins. Kept as the known-bad control — if the fixed rule above cannot beat
    /// it on the attention case, it proves nothing.
    fn unfiltered_ceiling(tables: &[&[KregEntry]]) -> usize {
        tables
            .iter()
            .map(|entries| entries.iter().map(|e| e.max_rows as usize).max().unwrap_or(0))
            .filter(|w| *w > 0)
            .min()
            .unwrap_or(usize::MAX)
    }

    /// Nothing an attention provider says may narrow the matmul capture gate.
    ///
    /// `libkreg_gqa_attn_rdna4-gfx1201.so` is one entry at `KREG_OP_FUSED_GQA_ATTN` with
    /// `max_rows = 1` (measured on the staged 3d-8 library: `op=7 ... rows=0..1`). Counting
    /// it as a matmul bound dropped `max_rows()` from 128 to 1, so the 72-row grouped verify
    /// step left the hipGraph for the host-staged path — 385 of 1499 verify matmuls eager,
    /// 140.05 -> 121.90 tok/s. The providers' own tables are fabricated here; nothing is
    /// loaded and no device is opened.
    #[test]
    fn an_attention_only_provider_does_not_clamp_the_matmul_ceiling() {
        let attn = [entry(KREG_OP_FUSED_GQA_ATTN, 1)];
        let matmul = [
            entry(KREG_OP_FUSED_DEQUANT_GEMV, 128),
            entry(KREG_OP_QGEMV, 128),
            entry(KREG_OP_QGEMM, 128),
        ];
        let mut tables = [attn.as_slice(), matmul.as_slice()];

        // Loading order must not matter.
        assert_eq!(matmul_max_rows(tables), Some(128));
        tables.reverse();
        assert_eq!(matmul_max_rows(tables), Some(128));

        // Known-bad control: the unfiltered rule clamps to the attention entry's 1.
        assert_eq!(unfiltered_ceiling(&[attn.as_slice(), matmul.as_slice()]), 1);

        // An attention provider on its own states no matmul bound at all.
        assert_eq!(matmul_max_rows([attn.as_slice()]), None);
        assert_eq!(unfiltered_ceiling(&[attn.as_slice()]), 1);
    }

    /// A narrower matmul provider still wins, and `max_rows = 0` means unbounded.
    #[test]
    fn the_narrowest_matmul_provider_sets_the_ceiling() {
        let wide = [entry(KREG_OP_QGEMV, 128)];
        let narrow = [entry(KREG_OP_FUSED_DEQUANT_GEMV, 64)];
        let unbounded = [entry(KREG_OP_QGEMM, 0)];
        assert_eq!(matmul_max_rows([wide.as_slice(), narrow.as_slice()]), Some(64));
        assert_eq!(
            matmul_max_rows([wide.as_slice(), unbounded.as_slice()]),
            Some(128)
        );
        // All unbounded: no clamp at all (`usize::MAX`, as `max_rows()` always returned).
        assert_eq!(matmul_max_rows([unbounded.as_slice()]), Some(usize::MAX));
        // No provider, or a provider with no entries, keeps the historical 16.
        assert_eq!(matmul_max_rows([&[][..]]), None);
    }
}
