//! External quantised-matmul substitution seam — the `rlx_mmvq_*` C ABI.
//!
//! When `RLX_CUDA_KERNEL_LIBS` lists one or more `.so` files (colon-separated),
//! every `Step::DequantMatmulGguf` / `Step::DequantGroupedMatmulGguf` dispatch
//! first offers the op to each library in order through the ABI fixed in
//! `docs/receipts/rlx-cuda-gemv-2026-11-29/README.md` §7 (v2 appends the
//! grouped-MoE tail). A library that answers `0` ran the op on the caller's
//! arena and stream; `1` means "not handled" and RLX's own lowering runs as if
//! the seam did not exist. No RLX behavior changes unless the env var is set.
//!
//! ABI v2 tail (grouped MoE): `idx_byte_off`, `num_experts`, `n_used`. A v1
//! library sees `abi_version = 2` and declines, which is the designed fallback.
//!
//! Numerics gate: `rlx_mmvq_caps.numerics != 0` (an approximate kernel, e.g.
//! llama.cpp's W4A8 matvec or NInfer's BF16 activation path) disables the
//! library unless `RLX_CUDA_KERNEL_ALLOW_INEXACT=1`.

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use std::ffi::{c_char, c_int, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

pub const KREG_DT_F32: u32 = 1;
pub const KREG_DT_BF16: u32 = 2;
pub const KREG_DT_F16: u32 = 3;

/// `rlx_mmvq_args` — byte-for-byte the C struct in the shim
/// (`src/kreg/adapter/kreg_rlx_shim.c`); offsets are bytes into one arena.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmvqArgs {
    pub abi_version: u32,
    /// 1 = GEMV m==1, 2 = GEMV m 2..=4, 3 = GEMM m>4, 4 = MoE grouped.
    pub op: u32,
    /// RLX `gpu_dequant_scheme_id` (0=Q4_K 2=Q6_K 11=NVFP4 20=Q8_0 ...).
    pub scheme: u32,
    /// ggml type id or 0xFFFFFFFF when the callee should not care.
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
    /// bit 0 = approximate numerics allowed (`RLX_CUDA_KERNEL_ALLOW_INEXACT`).
    pub flags: u32,
    pub stream: *mut c_void,
    // ---- v2 tail: grouped MoE ----
    pub idx_byte_off: u64,
    pub num_experts: u64,
    /// experts used per row (kreg `n_used`; Inkling-2 routes top-1 per call).
    pub n_used: u64,
    // ---- v3 tail: the arena's own byte size, so the shim can register the
    // whole buffer with a zero-copy provider once per base. ----
    pub arena_bytes: u64,
    // ---- v4 tail: modelopt planes (schemes 101/102) ----
    /// Weight scale plane (`[E][N][K/16]` e4m3 or `[E][N][K/32]` e8m0), bytes.
    pub s_byte_off: u64,
    /// `float[E+1]`: per-expert `amax[E]` then the outer-scale denominator, bytes.
    pub aux_byte_off: u64,
    /// 1 = F32, 2 = BF16 (see the shim's `dtype_of`).
    pub dtype_in: u32,
    pub dtype_out: u32,
    /// 1 = `idx_byte_off` points at i32 ids (planes); 0 = the f32 GGUF convention.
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

struct Provider {
    /// dlopen handle as usize: never closed, and raw pointers are not `Send`.
    _handle: usize,
    query: QueryFn,
    run: RunFn,
    path: String,
}

struct Registry {
    providers: Vec<Provider>,
    allow_inexact: bool,
}

pub static SERVED: AtomicU64 = AtomicU64::new(0);

/* RLX_MMVQ_PROFILE=1: per-call phase timers at the seam.  `sync` is the caller
 * stream drain the provider needs because ggml b12686 has no external-stream
 * API, `query` the numerics/resolve probe, `run` the provider itself.  A line
 * every 200 calls keeps the cost out of the measurement's way. */
static PROF_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static PROF_QUERY_NS: AtomicU64 = AtomicU64::new(0);
static PROF_RUN_NS: AtomicU64 = AtomicU64::new(0);
static PROF_CALLS: AtomicU64 = AtomicU64::new(0);
static PROF_ON: LazyLock<bool> = LazyLock::new(|| rlx_ir::env::flag("RLX_MMVQ_PROFILE"));

fn prof_sync(ns: u64) {
    if !*PROF_ON {
        return;
    }
    PROF_SYNC_NS.fetch_add(ns, Ordering::Relaxed);
}
fn prof_query(ns: u64) {
    if !*PROF_ON {
        return;
    }
    PROF_QUERY_NS.fetch_add(ns, Ordering::Relaxed);
}
fn prof_run(ns: u64) {
    if !*PROF_ON {
        return;
    }
    PROF_RUN_NS.fetch_add(ns, Ordering::Relaxed);
}
fn prof_done() {
    if !*PROF_ON {
        return;
    }
    let n = PROF_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(200) {
        eprintln!(
            "[rlx-mmvq-prof] calls={n} sync_ms={:.1} query_ms={:.1} run_ms={:.1} avg_run_us={:.1}",
            PROF_SYNC_NS.load(Ordering::Relaxed) as f64 / 1e6,
            PROF_QUERY_NS.load(Ordering::Relaxed) as f64 / 1e6,
            PROF_RUN_NS.load(Ordering::Relaxed) as f64 / 1e6,
            PROF_RUN_NS.load(Ordering::Relaxed) as f64 / 1e3 / n as f64,
        );
    }
}

/// Force the provider registry (one dlopen per library) and prewarm CUDA modules
/// inside the loaded providers so cold loads land at compile time, not inside `exec`.
pub fn prewarm(stream: &Arc<CudaStream>) {
    if !enabled() {
        return;
    }
    if let Some(reg) = registry() {
        if let Some(prov) = reg.providers.first() {
            let probe = MmvqArgs {
                abi_version: 3,
                op: 3,
                scheme: 20,
                ggml_type: 0xFFFFFFFF,
                m: 512,
                n: 2304,
                k: 2304,
                x_byte_off: 0,
                w_byte_off: 0,
                out_byte_off: 0,
                x_row_stride: 2304 * 4,
                out_row_stride: 2304 * 4,
                device: 0,
                flags: u32::from(reg.allow_inexact),
                stream: stream.cu_stream() as *mut c_void,
                idx_byte_off: 0,
                num_experts: 1,
                n_used: 1,
                arena_bytes: 0,
                s_byte_off: 0,
                aux_byte_off: 0,
                dtype_in: 1,
                dtype_out: 1,
                ids_i32: 0,
                pad_: 0,
            };
            let mut caps = MmvqCaps {
                numerics: 0,
                max_m: 0,
                tag: [0; 64],
            };
            unsafe {
                let _ = (prov.query)(3, &probe, &mut caps);
            }
        }
    }
    if let Some(kp) = rlx_ir::env::var("KREG_PATH") {
        type AdaPrewarmFn = unsafe extern "C" fn(*mut c_void) -> i32;
        for entry in kp.split(':').filter(|s| !s.is_empty()) {
            let cand = if entry.ends_with(".so") {
                entry.to_string()
            } else {
                format!("{entry}/libkreg_nvfp4_ada-sm89.so")
            };
            if let Ok(c) = std::ffi::CString::new(cand) {
                let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
                if !h.is_null() {
                    let sym = unsafe { dlsym(h, c"kreg_ada_prewarm".as_ptr()) };
                    if !sym.is_null() {
                        let f: AdaPrewarmFn = unsafe { std::mem::transmute(sym) };
                        unsafe {
                            let _ = f(stream.cu_stream() as *mut c_void);
                        }
                    }
                }
            }
        }
    }
}

fn registry() -> Option<&'static Registry> {
    static REG: LazyLock<Registry> = LazyLock::new(|| {
        let libs = rlx_ir::env::var("RLX_CUDA_KERNEL_LIBS").unwrap_or_default();
        let mut providers = Vec::new();
        for path in libs.split(':').filter(|p| !p.is_empty()) {
            let c = std::ffi::CString::new(path).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if h.is_null() {
                eprintln!("[rlx-mmvq] dlopen {path} failed");
                continue;
            }
            let q = unsafe { dlsym(h, c"rlx_mmvq_query".as_ptr()) };
            let r = unsafe { dlsym(h, c"rlx_mmvq_quant_matvec".as_ptr()) };
            let v = unsafe { dlsym(h, c"rlx_kernel_abi_version".as_ptr()) } as *const u32;
            let v = if v.is_null() { 0 } else { unsafe { *v } };
            if q.is_null() || r.is_null() || v != 1 {
                eprintln!("[rlx-mmvq] {path}: rlx_mmvq ABI mismatch (want 1)");
                continue;
            }
            providers.push(Provider {
                _handle: h as usize,
                query: unsafe { std::mem::transmute::<*mut c_void, QueryFn>(q) },
                run: unsafe { std::mem::transmute::<*mut c_void, RunFn>(r) },
                path: path.to_string(),
            });
        }
        if !providers.is_empty() {
            let names: Vec<&str> = providers.iter().map(|p| p.path.as_str()).collect();
            eprintln!(
                "[rlx-mmvq] {} kernel lib(s): {}",
                providers.len(),
                names.join(":")
            );
        }
        Registry {
            providers,
            allow_inexact: rlx_ir::env::flag("RLX_CUDA_KERNEL_ALLOW_INEXACT"),
        }
    });
    (!REG.providers.is_empty()).then_some(&REG)
}

/// Whether any external library is loaded (the seam's on/off switch).
pub fn enabled() -> bool {
    !rlx_ir::env::var("RLX_CUDA_KERNEL_LIBS")
        .unwrap_or_default()
        .is_empty()
}

/// The libraries the seam actually loaded, as `a.so:b.so` (or `none`), for a
/// caller that has to report which provider did not serve a step.
pub fn loaded_summary() -> String {
    match registry() {
        Some(r) => r
            .providers
            .iter()
            .map(|p| p.path.as_str())
            .collect::<Vec<_>>()
            .join(":"),
        None => "none".to_string(),
    }
}

/// Capture mode (`RLX_CUDA_KERNEL_CAPTURE=1`): the libraries named by
/// `RLX_CUDA_KERNEL_LIBS` are driven **enqueue-only on the caller's stream** —
/// no drain before, no synchronise after — so their kernels are real nodes of a
/// CUDA graph the caller is recording. That is what makes the GGUF steps
/// capturable at all (`step.rs::graph_capture_safe`); with it off they are host
/// steps and the schedule falls back to eager or segmented dispatch.
///
/// Read per call rather than frozen in a `LazyLock`: `rlx_ir::env` caches the
/// resolved value itself, so this is a map lookup, and a frozen copy would make
/// every later `env::set` — and every test that drives the flag — invisible.
pub fn capture_mode() -> bool {
    rlx_ir::env::flag("RLX_CUDA_KERNEL_CAPTURE")
}

/// Op code for an activation-row count.
fn op_of(m: u32) -> u32 {
    match m {
        1 => 1,
        2..=4 => 2,
        _ => 3,
    }
}

/// Offer one quantised matmul to the loaded libraries. Returns `true` when a
/// provider executed it on `stream` (the arena ordering is preserved: the
/// provider enqueues on the caller's own stream).
#[allow(clippy::too_many_arguments)]
pub fn try_quant_matmul(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: u32,
    n: u32,
    k: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    out_byte_off: u64,
) -> bool {
    try_grouped(
        ctx,
        stream,
        buffer,
        m,
        n,
        k,
        scheme_id,
        x_byte_off,
        w_byte_off,
        0,
        out_byte_off,
        0,
        1,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_quant_matmul_dt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
        ctx,
        stream,
        buffer,
        m,
        n,
        k,
        scheme_id,
        x_byte_off,
        w_byte_off,
        0,
        out_byte_off,
        0,
        1,
        dtype_in,
        dtype_out,
    )
}

/// Same, for the grouped MoE step (`idx` = f32 expert ids, one per row).
#[allow(clippy::too_many_arguments)]
pub fn try_grouped(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
        ctx,
        stream,
        buffer,
        m,
        n,
        k,
        scheme_id,
        x_byte_off,
        w_byte_off,
        idx_byte_off,
        out_byte_off,
        num_experts,
        n_used,
        KREG_DT_F32,
        KREG_DT_F32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_grouped_dt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let elem_in = if dtype_in == KREG_DT_F32 { 4u64 } else { 2u64 };
    let elem_out = if dtype_out == KREG_DT_F32 { 4u64 } else { 2u64 };
    let abi_version = if dtype_in == KREG_DT_F32 && dtype_out == KREG_DT_F32 {
        3
    } else {
        4
    };
    let op = if num_experts > 1 { 4 } else { op_of(m) };
    let args = MmvqArgs {
        abi_version,
        op,
        scheme: scheme_id,
        ggml_type: u32::MAX,
        m: m as u64,
        n: n as u64,
        k: k as u64,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        x_row_stride: k as u64 * elem_in,
        out_row_stride: n as u64 * elem_out,
        device: ctx.ordinal() as i32,
        flags: u32::from(reg.allow_inexact),
        stream: stream.cu_stream() as *mut c_void,
        idx_byte_off,
        num_experts: num_experts as u64,
        n_used: n_used as u64,
        arena_bytes: (buffer.len() * 4) as u64,
        s_byte_off: 0,
        aux_byte_off: 0,
        dtype_in,
        dtype_out,
        ids_i32: 0,
        pad_: 0,
    };
    dispatch(reg, &args, stream, buffer)
}

/// Offer one **modelopt planes** grouped expert GEMM to the loaded libraries.
/// `scheme_id` is the shim's 101 (NVFP4) / 102 (MXFP8); activations and the
/// result are BF16, `ids` is i32, and `aux` is the `float[E+1]` global scale.
#[allow(clippy::too_many_arguments)]
pub fn try_planes_grouped(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    rows: u32,
    used: u32,
    n: u32,
    k: u32,
    num_experts: u32,
    scheme_id: u32,
    x_byte_off: u64,
    w_byte_off: u64,
    s_byte_off: u64,
    aux_byte_off: u64,
    ids_byte_off: u64,
    out_byte_off: u64,
) -> bool {
    let Some(reg) = registry() else { return false };
    if rows == 0 || used == 0 || n == 0 || k == 0 || num_experts < 2 {
        return false;
    }
    let args = MmvqArgs {
        abi_version: 4,
        op: 4,
        scheme: scheme_id,
        ggml_type: u32::MAX,
        m: rows as u64,
        n: n as u64,
        k: k as u64,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        x_row_stride: k as u64 * 2,
        out_row_stride: n as u64 * 2,
        device: ctx.ordinal() as i32,
        flags: u32::from(reg.allow_inexact) | 1,
        stream: stream.cu_stream() as *mut c_void,
        idx_byte_off: ids_byte_off,
        num_experts: num_experts as u64,
        n_used: used as u64,
        arena_bytes: (buffer.len() * 4) as u64,
        s_byte_off,
        aux_byte_off,
        dtype_in: 2,
        dtype_out: 2,
        ids_i32: 1,
        pad_: 0,
    };
    dispatch(reg, &args, stream, buffer)
}

fn dispatch(
    reg: &Registry,
    args: &MmvqArgs,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
) -> bool {
    // The provider computes on its own backend stream; the arena values it
    // reads (x, ids) were produced on ours. Fence before, not after: the
    // provider synchronizes its own graph before returning.
    // RLX_MMVQ_ASYNC=1: the shim's event seam orders this stream against the
    // provider's, so the drain here is redundant (it stays the default: a
    // provider without the seam needs the stream quiet before it reads).
    // RLX_CUDA_KERNEL_CAPTURE=1 (`capture_mode`): the providers enqueue on THIS
    // stream (ggml's backend context is bound to it, NInfer takes it directly),
    // so stream order already orders the op — and a drain here would be
    // `cudaStreamSynchronize` on a capturing stream, i.e.
    // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (measured: docs/receipts/
    // rlx-graph-capture-2026-11-30/).
    let t0 = std::time::Instant::now();
    // Pass-2: async by default. Providers are reached through the kreg shim,
    // which records an event on THIS stream before running and makes the
    // provider's own stream wait on it, so a drain here is redundant — and it
    // was 385 full `cuStreamSynchronize` calls per pp512 prefill (~273 ms of
    // API time, 213 ms of GPU idle gaps). `RLX_MMVQ_ASYNC=0` restores the
    // conservative drain for a provider without the seam.
    let async_ok = rlx_ir::env::var("RLX_MMVQ_ASYNC")
        .map(|v| v != "0")
        .unwrap_or(true);
    if !capture_mode() && !async_ok {
        if let Err(e) = stream.synchronize() {
            let _ = e;
            return false;
        }
    }
    prof_sync(t0.elapsed().as_nanos() as u64);
    let (base, _guard) = buffer.device_ptr(stream);
    let base = base as *mut f32;
    let t1 = std::time::Instant::now();
    for p in &reg.providers {
        let mut caps = MmvqCaps {
            numerics: 0,
            max_m: 0,
            tag: [0; 64],
        };
        let q = unsafe { (p.query)(args.abi_version, args, &mut caps) };
        if q != 0 {
            continue;
        }
        if caps.numerics != 0 && !reg.allow_inexact {
            announce_once(&format!(
                "{} refused: approximate kernel, set RLX_CUDA_KERNEL_ALLOW_INEXACT=1",
                tag_str(&caps.tag)
            ));
            continue;
        }
        prof_query(t1.elapsed().as_nanos() as u64);
        let t2 = std::time::Instant::now();
        let r = unsafe { (p.run)(args, base) };
        prof_run(t2.elapsed().as_nanos() as u64);
        if r == 0 {
            SERVED.fetch_add(1, Ordering::Relaxed);
            announce_once(&format!("{} serving quantised matmuls", tag_str(&caps.tag)));
            prof_done();
            return true;
        }
    }
    prof_query(t1.elapsed().as_nanos() as u64);
    prof_done();
    false
}

fn tag_str(tag: &[u8; 64]) -> String {
    let end = tag.iter().position(|&b| b == 0).unwrap_or(tag.len());
    String::from_utf8_lossy(&tag[..end]).into_owned()
}

static ANNOUNCED: OnceLock<()> = OnceLock::new();
fn announce_once(msg: &str) {
    if ANNOUNCED.set(()).is_ok() {
        eprintln!("[rlx-mmvq] {msg}");
    }
}
