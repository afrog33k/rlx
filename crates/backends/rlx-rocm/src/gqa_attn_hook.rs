//! Fused bias+sink GQA decode attention hook (`libkreg_gqa_attn_rdna4-gfx1201.so`).
//!
//! Zero internal allocations during capture or replay and 100% `hipGraph`-capture-safe with the
//! runtime `*d_kv_len` updated by a 4-byte copy before each replay (the graph pins the pointer,
//! not the value). ABI and flags are the provider's (`kreg_gqa_attn.h`, `abi_version = 1`).

use crate::device::RocmContext;
use crate::hip::{HipBuffer, HipStream};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{Arc, LazyLock, Mutex};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

pub const KREG_GQA_ATTN_ABI_VERSION: u32 = 1;
pub const KREG_GQA_FLAG_FUSED_REL_BIAS: u32 = 1 << 0;
pub const KREG_GQA_FLAG_HAS_GATE: u32 = 1 << 1;
pub const KREG_GQA_FLAG_ROUND_BF16_PROBS: u32 = 1 << 2;
pub const KREG_GQA_FLAG_ROUND_BF16_OUT: u32 = 1 << 3;
pub const KREG_GQA_FLAG_OUT_F16: u32 = 1 << 5;
pub const KREG_GQA_FLAG_ONTHEFLY_REL_PROJ: u32 = 1 << 6;

#[repr(C)]
pub struct KregGqaDecodeAttnDesc {
    pub abi_version: u32,
    pub flags: u32,
    pub hq: u32,
    pub hkv: u32,
    pub hd: u32,
    pub num_splits: u32,
    pub num_warps: u32,
    pub kv_len_val: i32,
    pub ring_last_slot: i32,
    pub bias_stride: i32,
    pub rel_extent: i32,
    pub window: i32,
    pub qk_scale: f32,
    pub softcap: f32,
    pub q: *const f32,
    pub k_ring: *const f32,
    pub v_ring: *const f32,
    pub bias_or_rel_tab: *const f32,
    pub sink: *const f32,
    pub gate: *const f32,
    pub d_kv_len: *const i32,
    pub out: *mut f32,
    pub scratch: *mut c_void,
    pub scratch_bytes: u64,
}

type LaunchFn = unsafe extern "C" fn(*const KregGqaDecodeAttnDesc, *mut c_void) -> i32;
type ScratchFn = unsafe extern "C" fn(u32, u32, u32) -> u64;
/// The multi-row (verify) form: `(desc, rows, new_base, k_new, v_new, stream)`.
type VerifyLaunchFn = unsafe extern "C" fn(
    *const KregGqaDecodeAttnDesc,
    u32,
    i32,
    *const f32,
    *const f32,
    *mut c_void,
) -> i32;
type PromptFlashLaunchFn = unsafe extern "C" fn(
    *const KregGqaDecodeAttnDesc,
    u32,
    i32,
    *const f32,
    *const f32,
    *const f32,
    *mut c_void,
) -> i32;
type VerifyScratchFn = unsafe extern "C" fn(u32, u32, u32, u32) -> u64;

struct GqaLib {
    _handle: usize,
    launch: LaunchFn,
    scratch_fn: ScratchFn,
    /// Present only in a provider built with the multi-row entry points; a decode-only
    /// library still serves every one-row call, and the verify form says so when it is
    /// asked for.
    verify_launch: Option<VerifyLaunchFn>,
    verify_scratch_fn: Option<VerifyScratchFn>,
    prompt_flash_launch: Option<PromptFlashLaunchFn>,
}

fn lib_path() -> Option<String> {
    let v = rlx_ir::env::var("RLX_ROCM_GQA_ATTN_LIB")?;
    let t = v.trim();
    if t.is_empty() || matches!(t, "0" | "off" | "none" | "false") {
        None
    } else {
        Some(t.to_string())
    }
}

pub fn is_available() -> bool {
    lib_path().is_some_and(|p| std::path::Path::new(&p).exists())
}

static LIB: LazyLock<GqaLib> = LazyLock::new(|| {
    let path = lib_path().expect("rlx-rocm: RLX_ROCM_GQA_ATTN_LIB is not set");
    let cpath = CString::new(path.as_str()).expect("invalid GQA lib path");
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    assert!(!h.is_null(), "rlx-rocm: dlopen({path}) failed for GQA attn provider");
    let launch_sym = unsafe { dlsym(h, c"rlx_gqa_decode_attn_launch".as_ptr()) };
    let scratch_sym = unsafe { dlsym(h, c"rlx_gqa_decode_attn_scratch_bytes".as_ptr()) };
    assert!(
        !launch_sym.is_null() && !scratch_sym.is_null(),
        "rlx-rocm: missing rlx_gqa_decode_attn_* symbols in {path}"
    );
    let verify_launch = {
        let p = unsafe { dlsym(h, c"rlx_gqa_verify_attn_launch".as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, VerifyLaunchFn>(p) })
    };
    let verify_scratch_fn = {
        let p = unsafe { dlsym(h, c"rlx_gqa_verify_attn_scratch_bytes".as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, VerifyScratchFn>(p) })
    };
    let prompt_flash_launch = {
        let p = unsafe { dlsym(h, c"rlx_gqa_prompt_flash_attn_launch".as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, PromptFlashLaunchFn>(p) })
    };
    eprintln!(
        "[rlx-gqa-attn] loaded {path} (multi-row: {}, prompt-flash: {})",
        verify_launch.is_some() && verify_scratch_fn.is_some(),
        prompt_flash_launch.is_some(),
    );
    GqaLib {
        _handle: h as usize,
        launch: unsafe { std::mem::transmute::<*mut c_void, LaunchFn>(launch_sym) },
        scratch_fn: unsafe { std::mem::transmute::<*mut c_void, ScratchFn>(scratch_sym) },
        verify_launch,
        verify_scratch_fn,
        prompt_flash_launch,
    }
});

pub fn has_prompt_flash() -> bool {
    is_available() && LIB.prompt_flash_launch.is_some()
}

/// Pre-warm `libkreg_gqa_attn_rdna4-gfx1201.so` once per HIP context during `compile`/`bind`,
/// loading its `.hip_fatbin` before the first timed forward.
pub fn prewarm(ctx: &Arc<RocmContext>) {
    if !is_available() {
        return;
    }
    use std::collections::HashSet;
    use std::sync::OnceLock;
    static WARMED: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    let set = WARMED.get_or_init(|| Mutex::new(HashSet::new()));
    let key = ctx.ctx as usize;
    if set.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
        return;
    }
    let _ = LazyLock::force(&LIB);
    let scratch_bytes = unsafe { (LIB.scratch_fn)(32, 6, 128) }.max(1);
    if let (Ok(scratch_buf), Ok(buf)) = (
        HipBuffer::<u8>::alloc_zeros(&ctx.runtime, scratch_bytes as usize),
        HipBuffer::<f32>::alloc_zeros(&ctx.runtime, 4096),
    ) {
        let scratch_ptr = scratch_buf.ptr;
        let desc = KregGqaDecodeAttnDesc {
            abi_version: KREG_GQA_ATTN_ABI_VERSION,
            flags: 0,
            hq: 6,
            hkv: 2,
            hd: 128,
            num_splits: 32,
            num_warps: 4,
            kv_len_val: 1,
            ring_last_slot: 0,
            bias_stride: 1,
            rel_extent: 0,
            window: 0,
            qk_scale: 1.0,
            softcap: 0.0,
            q: buf.ptr as *const f32,
            k_ring: (buf.ptr + 4096) as *const f32,
            v_ring: (buf.ptr + 6144) as *const f32,
            bias_or_rel_tab: (buf.ptr + 8192) as *const f32,
            sink: (buf.ptr + 8448) as *const f32,
            gate: std::ptr::null(),
            d_kv_len: std::ptr::null(),
            out: (buf.ptr + 10240) as *mut f32,
            scratch: scratch_ptr as *mut c_void,
            scratch_bytes,
        };
        let _ = unsafe { (LIB.launch)(&desc, ctx.default_stream) };
        unsafe {
            let _ = (ctx.runtime.hip_stream_sync)(ctx.default_stream);
        }
    }
    set.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
}

/// One shared device scratch buffer per HIP context (399,360 B for 32 splits, 24 hq, 128 hd),
/// allocated once at compile time and reused across all 48 visits.
struct SharedScratch {
    _buf: HipBuffer<u8>,
    dev_ptr: u64,
    bytes: u64,
}

/// The scratch keys are `(context, rows-class)`: a verify graph needs one split-K table per
/// row, and a buffer is never replaced once a graph has baked its address into a step, so
/// each class gets its own allocation rather than growing a shared one.
static SCRATCH: LazyLock<Mutex<HashMap<(usize, u32, u32), SharedScratch>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn alloc_scratch(ctx: &Arc<RocmContext>, key: (usize, u32, u32), want: u64) -> (u64, u64) {
    let mut map = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = map.get(&key) {
        assert!(
            s.bytes >= want,
            "rlx-rocm: GQA scratch {} < required {}",
            s.bytes,
            want
        );
        return (s.dev_ptr, s.bytes);
    }
    let buf = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, want.max(1) as usize)
        .expect("rlx-rocm: failed to alloc GQA scratch");
    let dev_ptr = buf.ptr;
    map.insert(key, SharedScratch { _buf: buf, dev_ptr, bytes: want });
    (dev_ptr, want)
}

/// Split-K partitions per KV head for a `rows`-row launch.
///
/// The decode kernel's 32 stays for a decode step and a verify pass (both latency-bound with
/// little row parallelism). A prompt chunk already has `rows * hkv` CTAs to fill the part, so
/// it trades splits for scratch: the per-row table is `rows * splits * hq * (2 + hd)` f32,
/// which at 512 rows is 204 MiB with 32 splits and 25.6 MiB with 4 (hq 24, hd 128). The
/// compile arm and the launcher both ask here, so the allocated buffer and the launch agree.
pub fn splits_for_rows(rows: u32) -> u32 {
    if rows <= 16 {
        32
    } else if rows <= 64 {
        16
    } else if rows <= 256 {
        8
    } else {
        4
    }
}

/// This context's one-row scratch device address and size, allocated on first use.
pub fn ensure_scratch(ctx: &Arc<RocmContext>, num_splits: u32, hq: u32, hd: u32) -> (u64, u64) {
    let want = unsafe { (LIB.scratch_fn)(num_splits, hq, hd) };
    alloc_scratch(ctx, (ctx.ctx as usize, num_splits, 1), want)
}

/// This context's multi-row (`rows` tokens) scratch device address and size.
pub fn ensure_scratch_rows(
    ctx: &Arc<RocmContext>,
    num_splits: u32,
    hq: u32,
    hd: u32,
    rows: u32,
) -> (u64, u64) {
    let f = LIB.verify_scratch_fn.expect(
        "rlx-rocm: the loaded GQA provider has no rlx_gqa_verify_attn_scratch_bytes; \
         rebuild libkreg_gqa_attn_rdna4-gfx1201.so with the multi-row entry points",
    );
    let want = unsafe { f(num_splits, hq, hd, rows) };
    alloc_scratch(ctx, (ctx.ctx as usize, num_splits, rows.max(2)), want)
}

#[allow(clippy::too_many_arguments)]
fn make_desc(
    buffer: &HipBuffer<f32>,
    q_byte_off: u64,
    k_ring_byte_off: u64,
    v_ring_byte_off: u64,
    rel_tab_byte_off: u64,
    sink_byte_off: u64,
    gate_byte_off: u64,
    kv_len_byte_off: u64,
    out_byte_off: u64,
    scratch_ptr: u64,
    scratch_bytes: u64,
    num_splits: u32,
    hq: u32,
    hkv: u32,
    hd: u32,
    ring_last_slot: i32,
    bias_stride: i32,
    rel_extent: i32,
    window: i32,
    qk_scale: f32,
    flags: u32,
) -> KregGqaDecodeAttnDesc {
    let base = buffer.ptr;
    KregGqaDecodeAttnDesc {
        abi_version: KREG_GQA_ATTN_ABI_VERSION,
        flags,
        hq,
        hkv,
        hd,
        num_splits,
        num_warps: 4,
        kv_len_val: 0,
        ring_last_slot,
        bias_stride,
        rel_extent,
        window,
        qk_scale,
        softcap: 0.0,
        q: (base + q_byte_off) as *const f32,
        k_ring: (base + k_ring_byte_off) as *const f32,
        v_ring: (base + v_ring_byte_off) as *const f32,
        bias_or_rel_tab: (base + rel_tab_byte_off) as *const f32,
        sink: (base + sink_byte_off) as *const f32,
        gate: (base + gate_byte_off) as *const f32,
        d_kv_len: (base + kv_len_byte_off) as *const i32,
        out: (base + out_byte_off) as *mut f32,
        scratch: scratch_ptr as *mut c_void,
        scratch_bytes,
    }
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch(
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    q_byte_off: u64,
    k_ring_byte_off: u64,
    v_ring_byte_off: u64,
    rel_tab_byte_off: u64,
    sink_byte_off: u64,
    gate_byte_off: u64,
    kv_len_byte_off: u64,
    out_byte_off: u64,
    scratch_ptr: u64,
    scratch_bytes: u64,
    hq: u32,
    hkv: u32,
    hd: u32,
    ring_last_slot: i32,
    bias_stride: i32,
    rel_extent: i32,
    window: i32,
    qk_scale: f32,
    flags: u32,
) {
    let desc = make_desc(
        buffer, q_byte_off, k_ring_byte_off, v_ring_byte_off, rel_tab_byte_off, sink_byte_off,
        gate_byte_off, kv_len_byte_off, out_byte_off, scratch_ptr, scratch_bytes, 32, hq, hkv,
        hd, ring_last_slot, bias_stride, rel_extent, window, qk_scale, flags,
    );
    let rc = unsafe { (LIB.launch)(&desc, stream) };
    assert_eq!(rc, 0, "rlx_gqa_decode_attn_launch failed with kreg_status={rc}");
}

/// The multi-row form: `rows` causal query tokens in one launch pair. `new_base` is the KV
/// slot this call's first row occupies (the graph concatenates them after the history), and
/// the descriptor's `d_kv_len` is the LAST row's causal limit — the provider derives each
/// row's own limit and its key-slot mapping from the two.
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_verify(
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    q_byte_off: u64,
    k_ring_byte_off: u64,
    v_ring_byte_off: u64,
    rel_tab_byte_off: u64,
    sink_byte_off: u64,
    gate_byte_off: u64,
    kv_len_byte_off: u64,
    out_byte_off: u64,
    scratch_ptr: u64,
    scratch_bytes: u64,
    hq: u32,
    hkv: u32,
    hd: u32,
    new_base: i32,
    // This call's own keys/values, `[rows, hkv*hd]`, read in place (zero-copy verify).
    k_new_byte_off: u64,
    v_new_byte_off: u64,
    bias_stride: i32,
    rel_extent: i32,
    window: i32,
    qk_scale: f32,
    flags: u32,
    rows: u32,
) {
    let f = LIB.verify_launch.expect(
        "rlx-rocm: the loaded GQA provider has no rlx_gqa_verify_attn_launch; \
         rebuild libkreg_gqa_attn_rdna4-gfx1201.so with the multi-row entry points",
    );
    let desc = make_desc(
        buffer, q_byte_off, k_ring_byte_off, v_ring_byte_off, rel_tab_byte_off, sink_byte_off,
        gate_byte_off, kv_len_byte_off, out_byte_off, scratch_ptr, scratch_bytes,
        splits_for_rows(rows), hq, hkv, hd, new_base, bias_stride, rel_extent, window, qk_scale,
        flags,
    );
    let base = buffer.ptr;
    let k_new = (base + k_new_byte_off) as *const f32;
    let v_new = (base + v_new_byte_off) as *const f32;
    let rc = unsafe { f(&desc, rows, new_base, k_new, v_new, stream) };
    assert_eq!(rc, 0, "rlx_gqa_verify_attn_launch failed with kreg_status={rc}");
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_prompt_flash(
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    q_byte_off: u64,
    k_ring_byte_off: u64,
    v_ring_byte_off: u64,
    rel_tab_byte_off: u64,
    rel_proj_byte_off: u64,
    sink_byte_off: u64,
    gate_byte_off: u64,
    kv_len_byte_off: u64,
    out_byte_off: u64,
    scratch_ptr: u64,
    scratch_bytes: u64,
    hq: u32,
    hkv: u32,
    hd: u32,
    new_base: i32,
    k_new_byte_off: u64,
    v_new_byte_off: u64,
    bias_stride: i32,
    rel_extent: i32,
    window: i32,
    qk_scale: f32,
    flags: u32,
    rows: u32,
) {
    let f = LIB.prompt_flash_launch.expect(
        "rlx-rocm: the loaded GQA provider has no rlx_gqa_prompt_flash_attn_launch; \
         rebuild libkreg_gqa_attn_rdna4-gfx1201.so",
    );
    let desc = make_desc(
        buffer, q_byte_off, k_ring_byte_off, v_ring_byte_off, rel_tab_byte_off, sink_byte_off,
        gate_byte_off, kv_len_byte_off, out_byte_off, scratch_ptr, scratch_bytes,
        splits_for_rows(rows), hq, hkv, hd, new_base, bias_stride, rel_extent, window, qk_scale,
        flags,
    );
    let base = buffer.ptr;
    let k_new = (base + k_new_byte_off) as *const f32;
    let v_new = (base + v_new_byte_off) as *const f32;
    let rel_proj = if (flags & KREG_GQA_FLAG_ONTHEFLY_REL_PROJ) != 0 {
        (base + rel_proj_byte_off) as *const f32
    } else {
        std::ptr::null()
    };
    let rc = unsafe { f(&desc, rows, new_base, k_new, v_new, rel_proj, stream) };
    assert_eq!(rc, 0, "rlx_gqa_prompt_flash_attn_launch failed with kreg_status={rc}");
}
