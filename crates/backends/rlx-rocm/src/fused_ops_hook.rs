//! Coarser-ABI fused-ops hook (`libink2_fused_ops_gfx1201.so`) for Inkling-2-Mini on ROCm.
//!
//! Zero internal allocations during capture or replay and no host syncs: every entry is one
//! `hipGraph`-capturable launch on the stream it is given, exactly as the sm_89 provider was.
//! Built with `-ffp-contract=off` (see `kernels/ink2_fused_ops_hip.cpp`), so the BF16 rounds
//! and the divide-by-√5 convolution keep the reference's arithmetic.

use crate::device::RocmContext;
use crate::hip::{HipBuffer, HipStream};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

type RmsNormFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, f32, i32) -> i32;
type L2ClipFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, f32, f32, i32) -> i32;
type ArMixFn = unsafe extern "C" fn(*mut c_void, *const *const f32, i32, *const f32, *const f32, *mut f32, i32, i32, i32, f32, f32, i32) -> i32;
type Sconv4YFn = unsafe extern "C" fn(
    *mut c_void, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, *mut f32,
    i32, i32, i32, i32, i32, i32, f32,
) -> i32;
type RmsNorm3Fn = unsafe extern "C" fn(
    *mut c_void, *const f32, *const f32, *const f32, *const f32, *mut f32,
    i32, i32, f32, i32,
) -> i32;
type ArMixMultiFn = unsafe extern "C" fn(
    *mut c_void, *const *const f32, *const *const f32, *const *const f32,
    i32, i32, *mut f32, i32, i32, i32, f32, f32, i32, i32,
) -> i32;
type DflashGqaAttnSplitKFn = unsafe extern "C" fn(
    *mut c_void, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32,
    *mut f32, *mut c_void, i32, i32, i32, i32, i32, i32, i32,
) -> i32;
type DflashGqaAttnCombineFn =
    unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32) -> i32;
/// The library's launcher-signature tag (`ink2_fused_abi_version`). 3d-8 added the combine's
/// `block`/`nh` layout arguments; the loader refuses anything else.
type FusedAbiVersionFn = unsafe extern "C" fn() -> i32;
/// The tag this crate's call sites are written against.
const FUSED_ABI_VERSION: i32 = 3;
type Sconv4ShiftFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32) -> i32;
type DflashDynConvFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32;
type DflashTop16Fn = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, i32, i32, i32) -> i32;
type SoftcapSwiGluFn = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, i32, i32, f32, f32, i32, *const f32, *const f32) -> i32;
type KvCommitBatchFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32;
type ConvRollbackBatchFn = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, i32, i32, i32, i32) -> i32;
type MoeCombineFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, i32, i32, *const f32, *const f32) -> i32;
type GatePreFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, f32, i32, i32) -> i32;
type GatePostFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *mut f32, i32) -> i32;
type F32GemvKnFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32;
type GateUpPostFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32) -> i32;
type W2WmmaGemmFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, i32) -> i32;
type MoeRouterFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, f32) -> i32;
type GateFusedFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, f32, i32, i32) -> i32;
/// The multi-CTA gate: two launches a site (`gate_mc_p1` -> `gate_mc_p2`), the split-K
/// partials through a device scratch.
type GateMcFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, f32, i32, i32) -> i32;
/// The drafter's fused grouped-query attention with KV broadcast: `q`, the resident
/// past K/V, the block's own K/V, and the `[batch, total]` mask.
type DflashGqaAttnFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32;
type ArgmaxFn =
    unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, *mut c_void, i32, i32) -> i32;

struct FusedLib {
    _handle: usize,
    rms_norm: RmsNormFn,
    l2_clip: L2ClipFn,
    ar_mix: ArMixFn,
    sconv4_y: Sconv4YFn,
    rms_norm3: RmsNorm3Fn,
    ar_mix_multi: ArMixMultiFn,
    dflash_gqa_attn_splitk: DflashGqaAttnSplitKFn,
    dflash_gqa_attn_combine: DflashGqaAttnCombineFn,
    sconv4_shift: Sconv4ShiftFn,
    softcap_swiglu: SoftcapSwiGluFn,
    moe_combine: MoeCombineFn,
    moe_combine_f16: Option<MoeCombineFn>,
    gate_pre: GatePreFn,
    gate_post: GatePostFn,
    f32_gemv_kn: F32GemvKnFn,
    gate_up_post: GateUpPostFn,
    gate_up_post_wmma: Option<GateUpPostFn>,
    w2_wmma_gemm: Option<W2WmmaGemmFn>,
    gate_fused: GateFusedFn,
    gate_mc: GateMcFn,
    dflash_gqa_attn: DflashGqaAttnFn,
    moe_router: MoeRouterFn,
    dflash_dyn_conv: DflashDynConvFn,
    dflash_top16: DflashTop16Fn,
    kv_commit_batch: KvCommitBatchFn,
    conv_rollback_batch: ConvRollbackBatchFn,
    argmax: ArgmaxFn,
    abi_version: FusedAbiVersionFn,
}

fn lib_path() -> Option<String> {
    let v = rlx_ir::env::var("RLX_ROCM_INK2_FUSED_LIB")?;
    let t = v.trim();
    if t.is_empty() || matches!(t, "0" | "off" | "none" | "false") {
        None
    } else {
        Some(t.to_string())
    }
}

pub fn is_enabled() -> bool {
    lib_path().is_some()
}

static LIB: LazyLock<FusedLib> = LazyLock::new(|| {
    let path = lib_path().expect("rlx-rocm: RLX_ROCM_INK2_FUSED_LIB is not set");
    let cpath = CString::new(path.as_str()).expect("invalid fused ops lib path");
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    assert!(!h.is_null(), "rlx-rocm: dlopen({path}) failed for ink2 fused ops");
    macro_rules! sym {
        ($name:expr, $ty:ty) => {{
            let p = unsafe { dlsym(h, $name.as_ptr()) };
            assert!(!p.is_null(), "rlx-rocm: missing symbol {} in {path}", $name.to_string_lossy());
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    eprintln!("[rlx-ink2-fused] loaded {path}");
    let lib = FusedLib {
        _handle: h as usize,
        rms_norm: sym!(c"ink2_launch_rms_norm", RmsNormFn),
        l2_clip: sym!(c"ink2_launch_l2_clip", L2ClipFn),
        ar_mix: sym!(c"ink2_launch_ar_mix", ArMixFn),
        sconv4_y: sym!(c"ink2_launch_sconv4_y", Sconv4YFn),
        rms_norm3: sym!(c"ink2_launch_rms_norm3", RmsNorm3Fn),
        ar_mix_multi: sym!(c"ink2_launch_ar_mix_multi", ArMixMultiFn),
        dflash_gqa_attn_splitk: sym!(c"dflash_launch_gqa_attn_splitk", DflashGqaAttnSplitKFn),
        dflash_gqa_attn_combine: sym!(c"dflash_launch_gqa_attn_combine", DflashGqaAttnCombineFn),
        sconv4_shift: sym!(c"ink2_launch_sconv4_shift", Sconv4ShiftFn),
        softcap_swiglu: sym!(c"ink2_launch_softcap_swiglu", SoftcapSwiGluFn),
        moe_combine: sym!(c"ink2_launch_moe_combine", MoeCombineFn),
        moe_combine_f16: {
            let p = unsafe { dlsym(h, c"ink2_launch_moe_combine_f16".as_ptr()) };
            (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, MoeCombineFn>(p) })
        },
        gate_pre: sym!(c"ink2_launch_gate_pre", GatePreFn),
        gate_post: sym!(c"ink2_launch_gate_post", GatePostFn),
        f32_gemv_kn: sym!(c"ink2_launch_f32_gemv_kn", F32GemvKnFn),
        gate_up_post: sym!(c"ink2_launch_gate_up_post", GateUpPostFn),
        gate_up_post_wmma: {
            let p = unsafe { dlsym(h, c"ink2_launch_gate_up_post_wmma".as_ptr()) };
            (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, GateUpPostFn>(p) })
        },
        w2_wmma_gemm: {
            let p = unsafe { dlsym(h, c"ink2_launch_w2_wmma_gemm".as_ptr()) };
            (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, W2WmmaGemmFn>(p) })
        },
        gate_fused: sym!(c"ink2_launch_gate_fused", GateFusedFn),
        gate_mc: sym!(c"ink2_launch_gate_mc", GateMcFn),
        dflash_gqa_attn: sym!(c"dflash_launch_gqa_attn", DflashGqaAttnFn),
        moe_router: sym!(c"ink2_launch_moe_router", MoeRouterFn),
        dflash_dyn_conv: sym!(c"dflash_launch_dyn_conv", DflashDynConvFn),
        dflash_top16: sym!(c"dflash_launch_top16", DflashTop16Fn),
        kv_commit_batch: sym!(c"ink2_launch_kv_commit_batch", KvCommitBatchFn),
        conv_rollback_batch: sym!(c"ink2_launch_conv_rollback_batch", ConvRollbackBatchFn),
        argmax: sym!(c"ink2_launch_argmax", ArgmaxFn),
        abi_version: sym!(c"ink2_fused_abi_version", FusedAbiVersionFn),
    };
    // The combine gained `block`/`nh` in 3d-8. A pre-3d-8 library still exports the old
    // seven-argument symbol, so calling it with the new list would read `split_k` as
    // `block` and scatter the output into the wrong rows — silently. Refuse it instead.
    let abi = unsafe { (lib.abi_version)() };
    assert_eq!(
        abi, FUSED_ABI_VERSION,
        "rlx-rocm: {path} reports ink2 fused ABI {abi}, this build needs {FUSED_ABI_VERSION} \
         (3d-8 passes the combine's block/nh layout): set RLX_ROCM_INK2_FUSED_LIB to \
         /mnt/nvme/build/rlx-rocm-ink2/p3d8-stage/libink2_fused_ops_gfx1201.so"
    );
    lib
});

pub fn has_moe_combine_f16() -> bool {
    lib_available() && LIB.moe_combine_f16.is_some()
}

fn lib_available() -> bool {
    lib_path().is_some_and(|p| std::path::Path::new(&p).exists())
}

pub fn is_available() -> bool {
    lib_available()
}

pub fn has_gate_up_post_wmma() -> bool {
    lib_available() && LIB.gate_up_post_wmma.is_some()
}

/// Pre-warm `libink2_fused_ops_gfx1201.so` once per HIP context during `compile`/`bind`,
/// forcing `dlopen` and loading its `.hip_fatbin` before the first timed forward.
pub fn prewarm(ctx: &Arc<RocmContext>) {
    if !lib_available() {
        return;
    }
    static WARMED: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
    let set = WARMED.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let key = ctx.ctx as usize;
    if set.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
        return;
    }
    let _ = LazyLock::force(&LIB);
    if let Ok(buf) = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, 16) {
        let p = buf.ptr as *const f32;
        let out = (buf.ptr + 32) as *mut f32;
        let _ = unsafe { (LIB.rms_norm)(ctx.default_stream, p, std::ptr::null(), out, 1, 4, 1e-6, 0) };
        unsafe {
            let _ = (ctx.runtime.hip_stream_sync)(ctx.default_stream);
        }
    }
    set.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn try_w2_wmma_gemm(
    stream: HipStream,
    a_dev: u64,
    b_dev: u64,
    c_dev: u64,
    m: u32,
    k: u32,
    n: u32,
) -> bool {
    if !lib_available() {
        return false;
    }
    let Some(f) = LIB.w2_wmma_gemm else {
        return false;
    };
    let rc = unsafe {
        f(
            stream,
            a_dev as *const f32,
            b_dev as *const f32,
            c_dev as *mut f32,
            m as i32,
            k as i32,
            n as i32,
        )
    };
    rc == 0
}

/// One shared device scratch buffer per HIP context, allocated once (before any capture) and
/// reused by every `f32_gemv_kn`, `moe_router` and `argmax` launch in every visit.
struct SharedScratch {
    _buf: HipBuffer<u8>,
    dev_ptr: u64,
}

/// 4 MiB: the largest stage is `dflash`'s split-K attention at `block <= 16`, `split_k <= 16`
/// (`16 * 256 * 128 * 4 B` of partials + `[split_k, rows, 2]` `(m, l)` table).
pub const FUSED_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

fn scratch() -> &'static Mutex<HashMap<usize, SharedScratch>> {
    static S: OnceLock<Mutex<HashMap<usize, SharedScratch>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

/// This context's scratch device address, allocated on first use (at compile time, never during
/// capture).
pub fn ensure_scratch(ctx: &Arc<RocmContext>) -> u64 {
    let key = ctx.ctx as usize;
    let mut map = scratch().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = map.get(&key) {
        return s.dev_ptr;
    }
    let buf = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, FUSED_SCRATCH_BYTES)
        .expect("rlx-rocm: failed to alloc ink2 fused scratch");
    let dev_ptr = buf.ptr;
    map.insert(key, SharedScratch { _buf: buf, dev_ptr });
    dev_ptr
}

/// One CTA of `k_ink2_ar_mix` writes this many float4 of a row's output (256 floats). The
/// kernel reduces the whole row in every CTA, so the grid's `x` axis is only the write
/// partition — at `d` 2304 a verify pass runs `ceil(576/64) = 9` CTAs a row.
pub const AR_MIX_STRIPE: usize = 64;

/// The multi-CTA `k_ink2_ar_mix` grid: `(ceil(d4 / AR_MIX_STRIPE), rows)`, the same
/// arithmetic `ink2_launch_ar_mix` runs. `None` for an input the kernel refuses.
pub fn ar_mix_grid(d: usize, rows: usize) -> Option<(u32, u32)> {
    if d < 4 || rows < 1 {
        return None;
    }
    let d4 = d / 4;
    Some((d4.div_ceil(AR_MIX_STRIPE) as u32, rows as u32))
}

/// The two launches `ink2_launch_gate_mc` makes, and the partial table it needs:
/// `(split_k, gate_mc_p1 grid, gate_mc_p2 grid, scratch bytes)`. `split_k` follows the
/// standalone small-N GEMV at `K = 2*d` (`64` from 4096 up, else `32`), which is what
/// makes the fused pair's `zeta` bit-identical to the three-kernel pipeline's.
pub fn gate_mc_plan(d: usize, r: usize, rows: usize) -> Option<(u32, (u32, u32), (u32, u32), usize)> {
    if d == 0 || !d.is_multiple_of(4) || r == 0 || r > 128 || rows == 0 {
        return None;
    }
    let split_k = if 2 * d >= 4096 { 64 } else { 32 };
    let bytes = rows * split_k as usize * r * 4;
    if bytes > FUSED_SCRATCH_BYTES {
        return None;
    }
    Some((
        split_k as u32,
        (split_k as u32, rows as u32),
        (d.div_ceil(32) as u32, rows as u32),
        bytes,
    ))
}

/// The scratch a split-K `dflash.gqa_attn` needs, in bytes: `o_part [split_k, rows, dh]`
/// then `ml [split_k, rows, 2]` — `None` for a shape or split the kernel refuses or a
/// layout past the one shared buffer. `rows` is `batch * nh * block`.
pub fn gqa_splitk_scratch_bytes(rows: usize, dh: usize, split_k: usize) -> Option<usize> {
    if rows == 0 || dh == 0 || dh > 512 || !(1..=8).contains(&split_k) {
        return None;
    }
    let bytes = split_k * rows * dh * 4 + split_k * rows * 2 * 4;
    (bytes <= FUSED_SCRATCH_BYTES).then_some(bytes)
}

/// Native `dflash_gqa_attn_splitk` scratch size in bytes (supports `split_k` up to 16).
pub fn gqa_native_splitk_scratch_bytes(rows: usize, dh: usize, split_k: usize) -> Option<usize> {
    if rows == 0 || dh == 0 || dh > 512 || !(1..=16).contains(&split_k) {
        return None;
    }
    let bytes = split_k * rows * dh * 4 + split_k * rows * 2 * 4;
    (bytes <= FUSED_SCRATCH_BYTES).then_some(bytes)
}

#[derive(Debug, Clone)]
pub enum Ink2FusedKind {
    RmsNorm { rows: i32, d: i32, eps: f32, round_bf16: i32, has_w: bool },
    /// Three weighted RMSNorms over one shared weight, one launch: inputs
    /// `x0, x1, x2, w`, output `[3, rows, d]` (the caller narrows the three slices).
    RmsNorm3 { rows: i32, d: i32, eps: f32, round_bf16: i32 },
    /// `rows` is `seq * heads`: one row per (token, head) pair, so `heads` picks the
    /// per-head scale and the per-token `tau`.
    L2Clip { rows: i32, heads: i32, d: i32, thr: f32, eps: f32, round_bf16: i32, has_scale: bool, has_tau: bool },
    /// `rows` is the token count; `q_broadcast` says the query is a single `[d]` row (the
    /// query tables are `[1, 1, h]`) rather than one per row.
    ArMix { rows: i32, n_src: i32, d: i32, eps: f32, res_scale: f32, round_bf16: i32, has_norm: bool, q_broadcast: bool },
    /// `qs` query slices against one shared source list, one launch (`ar_mix_multi`):
    /// `Q` (2..=4) queries, each `[d]` when `q_broadcast` else `[rows, d]`, then the same
    /// number of `[d]` post-mix weights when `has_norm`, then the `n_src` sources. Output
    /// `[Q, rows, d]`.
    ArMixMulti { rows: i32, n_src: i32, nq: i32, d: i32, eps: f32, res_scale: f32, round_bf16: i32, has_norm: bool, q_broadcast: bool },
    /// `hist_byte_off` / `state_byte_off` are this visit's `[3 + seq, c]` rollback slice and
    /// `[3, c]` state slice, or `u64::MAX` when the pass keeps none. `post_norm` folds the
    /// site's own post-processing in: 0 none, 1 per-head RMS norm, 2 per-head L2 clip to
    /// `clip_thr`.
    Sconv4Y { rows: i32, c: i32, heads: i32, round_bf16: i32, has_dyn: bool, hist_byte_off: u64, state_byte_off: u64, post_norm: i32, tail: i32, clip_thr: f32 },
    Sconv4Shift { c: i32, seq: i32 },
    SoftcapSwiGlu { rows: i32, inter: i32, gate_cap: f32, up_cap: f32, round_bf16: i32, has_scale: bool },
    MoeCombine { rows: i32, tk: i32, h: i32, wts_off: i32, has_scale: bool },
    MoeCombineF16 { rows: i32, tk: i32, h: i32, wts_off: i32, has_scale: bool },
    GatePre { rows: i32, d: i32, eps: f32, round_bf16: i32 },
    GatePost { d: i32 },
    F32GemvKn { rows: i32, k: i32, n: i32, round_bf16: i32, scratch_ptr: u64 },
    GateUpPost { rows: i32, d: i32, r: i32 },
    GateUpPostWmma { rows: i32, d: i32, r: i32 },
    /// The whole controller gate — both norms, the rank-`r` GEMV against `down`, and the
    /// forget/gain up+post — in one launch, `zeta` shared through LDS. Inputs, in order:
    /// `h`, `m`, `down`, `forget`, `gain`.
    GateFused { rows: i32, d: i32, r: i32, eps: f32, round_bf16: i32 },
    /// The multi-CTA controller gate, TWO launches a site: both RMS norms folded into the
    /// split-K GEMV's pass 1 (`grid = (split_k, rows)`, 576 CTAs at a verify pass), then
    /// the rank reduction folded into the forget/gain post (`grid = (ceil(d/32), rows)`).
    /// Bit-identical to `GatePre` + `F32GemvKn` + `GateUpPost`; `scratch_ptr` is the
    /// shared fused scratch holding `rows x split_k x r` partials.
    GateMc { rows: i32, d: i32, r: i32, eps: f32, round_bf16: i32, scratch_ptr: u64 },
    /// The drafter's grouped-query attention reading the past cache and the block's own
    /// rows directly (no `concat`, no `repeat_kv`, no transposes): inputs `q`, `past_k`,
    /// `past_v`, `blk_k`, `blk_v`, `mask [batch, total]`.
    DflashGqaAttn { batch: i32, block: i32, past: i32, nh: i32, nkv: i32, dh: i32 },
    /// The same attention split across `split_k` key ranges, two launches (the split, then
    /// its combine) through `scratch_ptr` — `o_part [split_k, rows, dh]` then
    /// `ml [split_k, rows, 2]` (see [`gqa_splitk_scratch_bytes`]).
    DflashGqaAttnSplitK { batch: i32, block: i32, past: i32, nh: i32, nkv: i32, dh: i32, split_k: i32, scratch_ptr: u64 },
    MoeRouter { rows: i32, k: i32, e: i32, tk: i32, route_scale: f32, scratch_ptr: u64 },
    /// DFlash2's grouped dynamic depthwise convolution, one launch for the ~20-node
    /// unrolled chain. Inputs, in order: `x [b,s,h]`, `delta [b,s,2·k·ng]`, `base [2,k,h]`.
    DflashDynConv { b: i32, s: i32, h: i32, k: i32, gsz: i32, side: i32 },
    /// DFlash2's fused top-16 (Basalt #974): one CTA a row, a per-thread candidate list
    /// merged through a bitonic LDS network, `Op::TopK`'s slate exactly.
    DflashTop16 { rows: i32, inner: i32, k: i32 },
    /// `x` is `[rows, n]` (a decode row, or a verify pass's `seq` rows); `out` is `[rows]`.
    Argmax { n: i32, rows: i32, scratch_ptr: u64 },
}
/// One launch of `kind`. `in_byte_offs` are byte offsets into `buffer` (the arena), in the order
/// the provider takes its input pointers; `out_byte_off` is the output's.
pub fn launch(
    stream: HipStream,
    buffer: &HipBuffer<f32>,
    kind: &Ink2FusedKind,
    in_byte_offs: &[u64],
    out_byte_off: u64,
) {
    let base = buffer.ptr;
    let st = stream;
    let ptr = |i: usize| (base + in_byte_offs[i]) as *const f32;
    let out = (base + out_byte_off) as *mut f32;

    let rc = match *kind {
        Ink2FusedKind::RmsNorm { rows, d, eps, round_bf16, has_w } => {
            let w = if has_w { ptr(1) } else { std::ptr::null() };
            unsafe { (LIB.rms_norm)(st, ptr(0), w, out, rows, d, eps, round_bf16) }
        }
        Ink2FusedKind::L2Clip { rows, heads, d, thr, eps, round_bf16, has_scale, has_tau } => {
            let mut idx = 1usize;
            let sc = if has_scale { let p = ptr(idx); idx += 1; p } else { std::ptr::null() };
            let tau = if has_tau { ptr(idx) } else { std::ptr::null() };
            unsafe { (LIB.l2_clip)(st, ptr(0), sc, tau, out, rows, heads, d, thr, eps, round_bf16) }
        }
        Ink2FusedKind::ArMix { rows, n_src, d, eps, res_scale, round_bf16, has_norm, q_broadcast } => {
            let q = ptr(0);
            let norm = if has_norm { ptr(1) } else { std::ptr::null() };
            let s0 = if has_norm { 2usize } else { 1usize };
            let mut srcs = [std::ptr::null::<f32>(); 16];
            for i in 0..(n_src as usize) {
                srcs[i] = ptr(s0 + i);
            }
            unsafe {
                (LIB.ar_mix)(
                    st, srcs.as_ptr(), n_src, q, norm, out,
                    rows, i32::from(q_broadcast), d, eps, res_scale, round_bf16,
                )
            }
        }
        Ink2FusedKind::RmsNorm3 { rows, d, eps, round_bf16 } => unsafe {
            (LIB.rms_norm3)(st, ptr(0), ptr(1), ptr(2), ptr(3), out, rows, d, eps, round_bf16)
        },
        Ink2FusedKind::ArMixMulti { rows, n_src, nq, d, eps, res_scale, round_bf16, has_norm, q_broadcast } => {
            let nq = nq as usize;
            let n = n_src as usize;
            let mut qp = [std::ptr::null::<f32>(); 4];
            let mut np = [std::ptr::null::<f32>(); 4];
            let mut srcs = [std::ptr::null::<f32>(); 16];
            for i in 0..nq {
                qp[i] = ptr(i);
                if has_norm {
                    np[i] = ptr(nq + i);
                }
            }
            let s0 = if has_norm { 2 * nq } else { nq };
            for i in 0..n {
                srcs[i] = ptr(s0 + i);
            }
            unsafe {
                (LIB.ar_mix_multi)(
                    st, qp.as_ptr(), np.as_ptr(), srcs.as_ptr(), n_src, nq as i32, out,
                    rows, i32::from(q_broadcast), d, eps, res_scale, round_bf16,
                    i32::from(has_norm),
                )
            }
        }
        Ink2FusedKind::Sconv4Y { rows, c, heads, round_bf16, has_dyn, hist_byte_off, state_byte_off, post_norm, tail, clip_thr } => {
            let dyn_p = if has_dyn { ptr(3) } else { std::ptr::null() };
            let hist = if hist_byte_off == u64::MAX {
                std::ptr::null_mut()
            } else {
                (base + hist_byte_off) as *mut f32
            };
            // The state slice the shift kernel used to write: the same three rows this
            // launch already reads, so a fused verify pass spends no second launch on them.
            let st_new = if state_byte_off == u64::MAX {
                std::ptr::null_mut()
            } else {
                (base + state_byte_off) as *mut f32
            };
            unsafe {
                (LIB.sconv4_y)(
                    st, ptr(0), ptr(1), ptr(2), dyn_p, out, hist, st_new,
                    c, heads, round_bf16, rows, post_norm, tail, clip_thr,
                )
            }
        }
        Ink2FusedKind::DflashGqaAttnSplitK { batch, block, past, nh, nkv, dh, split_k, scratch_ptr } => unsafe {
            (LIB.dflash_gqa_attn_splitk)(
                st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5), out,
                scratch_ptr as *mut c_void, batch, block, past, nh, nkv, dh, split_k,
            )
        },
        Ink2FusedKind::Sconv4Shift { c, seq } => unsafe { (LIB.sconv4_shift)(st, ptr(0), ptr(1), out, c, seq) },
        Ink2FusedKind::SoftcapSwiGlu { rows, inter, gate_cap, up_cap, round_bf16, has_scale } => {
            let ws = if has_scale { ptr(1) } else { std::ptr::null() };
            let ei = if has_scale { ptr(2) } else { std::ptr::null() };
            unsafe { (LIB.softcap_swiglu)(st, ptr(0), out, rows, inter, gate_cap, up_cap, round_bf16, ws, ei) }
        }
        Ink2FusedKind::MoeCombine { rows, tk, h, wts_off, has_scale } => {
            let ws = if has_scale { ptr(2) } else { std::ptr::null() };
            let ei = if has_scale { ptr(3) } else { std::ptr::null() };
            unsafe { (LIB.moe_combine)(st, ptr(0), ptr(1), out, rows, tk, h, wts_off, ws, ei) }
        }
        Ink2FusedKind::MoeCombineF16 { rows, tk, h, wts_off, has_scale } => {
            let f = LIB.moe_combine_f16.expect("ink2_launch_moe_combine_f16 missing in ink2 fused ops lib");
            let ws = if has_scale { ptr(2) } else { std::ptr::null() };
            let ei = if has_scale { ptr(3) } else { std::ptr::null() };
            unsafe { f(st, ptr(0), ptr(1), out, rows, tk, h, wts_off, ws, ei) }
        }
        Ink2FusedKind::GatePre { rows, d, eps, round_bf16 } => {
            unsafe { (LIB.gate_pre)(st, ptr(0), ptr(1), out, d, eps, round_bf16, rows) }
        }
        Ink2FusedKind::GatePost { d } => unsafe { (LIB.gate_post)(st, ptr(0), ptr(1), ptr(2), ptr(3), out, d) },
        Ink2FusedKind::F32GemvKn { rows, k, n, round_bf16, scratch_ptr } => unsafe {
            (LIB.f32_gemv_kn)(st, ptr(0), ptr(1), out, scratch_ptr as *mut f32, k, n, round_bf16, rows)
        },
        Ink2FusedKind::GateUpPost { rows, d, r } => unsafe {
            (LIB.gate_up_post)(st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), out, d, r, rows)
        },
        Ink2FusedKind::GateUpPostWmma { rows, d, r } => {
            let f = LIB.gate_up_post_wmma.expect("ink2_launch_gate_up_post_wmma missing in ink2 fused ops lib");
            unsafe { f(st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), out, d, r, rows) }
        }
        Ink2FusedKind::GateFused { rows, d, r, eps, round_bf16 } => unsafe {
            (LIB.gate_fused)(
                st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), out, d, r, eps, round_bf16, rows,
            )
        },
        Ink2FusedKind::GateMc { rows, d, r, eps, round_bf16, scratch_ptr } => unsafe {
            (LIB.gate_mc)(
                st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), out, scratch_ptr as *mut f32,
                d, r, eps, round_bf16, rows,
            )
        },
        Ink2FusedKind::DflashGqaAttn { batch, block, past, nh, nkv, dh } => unsafe {
            (LIB.dflash_gqa_attn)(
                st, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5), out,
                batch, block, past, nh, nkv, dh,
            )
        },
        Ink2FusedKind::MoeRouter { rows, k, e, tk, route_scale, scratch_ptr } => unsafe {
            (LIB.moe_router)(
                st, ptr(0), ptr(1), ptr(2), out, scratch_ptr as *mut f32,
                rows, k, e, tk, route_scale,
            )
        },
        Ink2FusedKind::DflashDynConv { b, s, h, k, gsz, side } => unsafe {
            (LIB.dflash_dyn_conv)(st, ptr(0), ptr(1), ptr(2), out, b, s, h, k, gsz, side)
        },
        Ink2FusedKind::DflashTop16 { rows, inner, k } => unsafe {
            (LIB.dflash_top16)(st, ptr(0), out, inner, k, rows)
        },
        Ink2FusedKind::Argmax { n, rows, scratch_ptr } => unsafe {
            (LIB.argmax)(st, ptr(0), out, scratch_ptr as *mut c_void, n, rows)
        },
    };
    assert_eq!(rc, 0, "ink2 fused op launch failed with rc={rc}");
}

/// The combine half of the split-K draft attention on `stream`: `rows` window rows of
/// `(m, l, o)` partials (layout: `gqa_splitk_scratch_bytes`) merged into `out`. The pair's
/// first half is `dflash_launch_gqa_attn_splitk`, which runs both back to back; this entry
/// is for a caller that wants the stages apart. `block` and `nh` are the output's
/// `[batch, block, nh, dh]` strides (`rows = batch * block * nh`); the partials keep the
/// split kernel's `[batch, nh, block]` row numbering, and the combine scatters between
/// them. Returns the launch's rc (0 = ok).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn gqa_attn_combine(
    stream: HipStream,
    o_part: u64,
    ml: u64,
    out: u64,
    rows: i32,
    dh: i32,
    split_k: i32,
    block: i32,
    nh: i32,
) -> i32 {
    unsafe {
        (LIB.dflash_gqa_attn_combine)(
            stream,
            o_part as *const f32,
            ml as *const f32,
            out as *mut f32,
            rows,
            dh,
            split_k,
            block,
            nh,
        )
    }
}

/// Batched KV commit on `stream`: every visit's accepted rows of K and V in ONE launch,
/// from the verify graph's `[visits, seq, kvd]` output slots to the resident
/// `[visits, ctx, kvd]` cache slots. Raw device pointers — the caller resolves arena
/// byte offsets (see `backend::mod::commit_kv_batch`), so this is the same D2D byte
/// move `feed_kv_row` made row by row. Returns the launch's rc (0 = ok).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn kv_commit_batch(
    stream: HipStream,
    src_k: u64,
    src_v: u64,
    dst_k: u64,
    dst_v: u64,
    visits: i32,
    seq: i32,
    keep1: i32,
    ctx: i32,
    at: i32,
    kvd: i32,
) -> i32 {
    unsafe {
        (LIB.kv_commit_batch)(
            stream,
            src_k as *const f32,
            src_v as *const f32,
            dst_k as *mut f32,
            dst_v as *mut f32,
            visits,
            seq,
            keep1,
            ctx,
            at,
            kvd,
        )
    }
}

/// Batched conv rollback on `stream`: one site's `visits × 3` carried rows, sliced out of
/// its `[visits, 3 + seq, c]` history slot into the resident `[visits, 3, c]` state slot —
/// the copy `rollback()` used to build on the host. Returns the launch's rc (0 = ok).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn conv_rollback_batch(
    stream: HipStream,
    src: u64,
    dst: u64,
    visits: i32,
    rows: i32,
    keep1: i32,
    c: i32,
) -> i32 {
    unsafe { (LIB.conv_rollback_batch)(stream, src as *const f32, dst as *mut f32, visits, rows, keep1, c) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The verify pass's GEMV stage stacks one split-K partial table per token:
    /// `rows 16 × split_k 64 × N 128 × 4 B = 512 KiB`, and the router's stage
    /// (`16 × 32 × 128 × 4 B = 256 KiB`) is half of it. 3d-7's split-K draft attention is the
    /// new high-water mark (`split 8 × rows 256 × dh 128 × 4 B` = 1 MiB of partials plus
    /// 16 KiB of `(m, l)`). The buffer is one allocation per context, made at compile time,
    /// so it must cover the widest stage of every op it serves.
    #[test]
    fn the_fused_scratch_covers_a_sixteen_row_verify_pass() {
        let widest_gemv = 16 * 64 * 128 * 4;
        assert!(
            FUSED_SCRATCH_BYTES >= widest_gemv,
            "{} B of scratch cannot hold a 16-row GEMV stage ({widest_gemv} B)",
            FUSED_SCRATCH_BYTES
        );
        // The router's own stage (`split_k` 32) and a DFlash2 verify pass's 9 rows.
        assert!(FUSED_SCRATCH_BYTES >= 16 * 32 * 128 * 4);
        assert!(FUSED_SCRATCH_BYTES >= 9 * 64 * 128 * 4);
    }

    /// 3d-7: the split-K draft attention's scratch layout — `[split_k, rows, dh]` partials
    /// then `[split_k, rows, 2]` metadata — and the refusals its launcher shares. The
    /// drafter's own shape (32 heads × 8 block rows, dh 128, 8 ways at ctx 1024) is the
    /// largest stage the one buffer holds.
    #[test]
    fn the_split_k_attention_scratch_fits_the_shared_buffer() {
        let rows = 32 * 8; // nh 32 x block 8: the drafter's 256 query rows
        let bytes = gqa_splitk_scratch_bytes(rows, 128, 8).expect("8 ways of 256 x 128");
        assert_eq!(bytes, 8 * rows * 128 * 4 + 8 * rows * 2 * 4);
        assert!(bytes <= FUSED_SCRATCH_BYTES);
        assert!(bytes > 16 * 64 * 128 * 4, "the attention's partials are the high-water mark");
        // A 4-way split of the same rows is half the partials.
        assert_eq!(
            gqa_splitk_scratch_bytes(rows, 128, 4),
            Some(4 * rows * 128 * 4 + 4 * rows * 2 * 4)
        );
        // Refusals the C launcher shares: no rows, no head dim, past the kernel's 512, a
        // split outside 1..=8.
        assert_eq!(gqa_splitk_scratch_bytes(0, 128, 8), None);
        assert_eq!(gqa_splitk_scratch_bytes(rows, 0, 8), None);
        assert_eq!(gqa_splitk_scratch_bytes(rows, 1000, 8), None);
        assert_eq!(gqa_splitk_scratch_bytes(rows, 128, 0), None);
        assert_eq!(gqa_splitk_scratch_bytes(rows, 128, 9), None);
    }

    /// With no provider loaded the capture gate keeps its old 16-row bound: asserting a wider
    /// one would be a guess about a library that was never looked at.
    #[test]
    fn no_provider_keeps_the_conservative_row_bound() {
        if rlx_ir::env::var("RLX_ROCM_KERNEL_LIBS").is_some_and(|v| !v.is_empty()) {
            return;
        }
        assert_eq!(crate::kreg_hook::max_rows(), 16);
    }

    /// 3d-6 P0-1: `k_ink2_ar_mix` went from one CTA a row (9 CTAs on a 64-CU part) to a
    /// CTA a 64-float4 write stripe, every CTA still reducing the whole row itself so the
    /// weights stay bit-identical. At the model's `d = 2304` a verify pass must be 81
    /// CTAs — the whole part — and past it for the 16-row widest case.
    #[test]
    fn ar_mix_spreads_a_verify_pass_over_the_whole_part() {
        assert_eq!(ar_mix_grid(2304, 9), Some((9, 9)), "81 CTAs at d 2304, 9 rows");
        assert_eq!(ar_mix_grid(2304, 16), Some((9, 16)), "144 CTAs at the widest verify");
        assert_eq!(ar_mix_grid(2304, 1), Some((9, 1)), "a decode step is 9 CTAs, not 1");
        // The stripe covers every float4 exactly once: 9 x 64 >= d4 (576), and an eighth
        // stripe of 72 would leave CTA 8 empty.
        let (grid_x, _) = ar_mix_grid(2304, 9).unwrap();
        assert!(grid_x as usize * AR_MIX_STRIPE >= 2304 / 4);
        assert!(((grid_x - 1) as usize) * AR_MIX_STRIPE < 2304 / 4);
        // Refusals the C launcher shares.
        assert_eq!(ar_mix_grid(0, 9), None);
        assert_eq!(ar_mix_grid(2304, 0), None);
    }

    /// 3d-6 P0-2: the gate is TWO launches a site. Stage 1 keeps the standalone GEMV's
    /// `(split_k, rows)` grid — 576 CTAs at `d 2304` — and stage 2 keeps
    /// `gate_up_post`'s 72 blocks a row, so the fusion must not starve the part.
    #[test]
    fn gate_mc_keeps_both_stages_multi_cta() {
        let (split_k, p1, p2, bytes) = gate_mc_plan(2304, 64, 9).expect("d 2304 r 64 rows 9");
        assert_eq!(split_k, 64, "K = 2*d = 4608 takes the 64-way split");
        assert_eq!(p1, (64, 9), "stage 1: 576 CTAs, the old GEMV's own grid");
        assert_eq!(p2, (72, 9), "stage 2: gate_up_post's 72 blocks a row");
        assert_eq!(bytes, 9 * 64 * 64 * 4, "rows x split_k x r floats of partials");
        assert!(bytes <= FUSED_SCRATCH_BYTES, "and it fits the one shared scratch");
        // The widest verify pass still fits.
        let (_, p1, _, bytes) = gate_mc_plan(2304, 64, 16).unwrap();
        assert_eq!(p1, (64, 16));
        assert!(bytes <= FUSED_SCRATCH_BYTES);
        // A narrow model takes the 32-way split, as the standalone GEMV does.
        assert_eq!(gate_mc_plan(1024, 32, 4).unwrap().0, 32);
        // Refusals the C launcher shares.
        assert_eq!(gate_mc_plan(2304, 129, 9), None, "r > 128");
        assert_eq!(gate_mc_plan(2302, 64, 9), None, "d % 4 != 0");
    }
}
