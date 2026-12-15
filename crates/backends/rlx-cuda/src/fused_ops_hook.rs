//! Coarser-ABI Fused Ops hook (`libink2_fused_ops_sm89.so`) for Inkling-2-Mini.
//! Zero internal allocations during capture/replay; 100% `cudaGraph` capture-safe; `--fmad=false` exact.

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

type RmsNormFn =
    unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, f32, i32) -> i32;
type L2ClipFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    f32,
    f32,
    i32,
    i32,
) -> i32;
type ArMixFn = unsafe extern "C" fn(
    *mut c_void,
    *const *const f32,
    i32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    f32,
    f32,
    i32,
    i32,
) -> i32;
type Sconv4YFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type GqaVerifyAttnFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    i32,
    i32,
) -> i32;
type Sconv4ShiftFn =
    unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32) -> i32;
type Sconv4Tail3Fn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
) -> i32;
type GatherRowFn = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32) -> i32;
type SoftcapSwiGluFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *mut f32,
    i32,
    i32,
    f32,
    f32,
    i32,
    *const f32,
    *const f32,
) -> i32;
type MoeCombineFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
) -> i32;
type GatePreFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    f32,
    i32,
    i32,
    i32,
) -> i32;
type GatePostFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
) -> i32;
type F32GemvKnFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    i32,
) -> i32;
type F32GemvKnP1Fn =
    unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32, i32) -> i32;
type GateUpPostFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    *const f32,
    i32,
    i32,
    i32,
) -> i32;
type ArMix4QFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    f32,
    f32,
    i32,
) -> i32;
type MoeRouterFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    i32,
) -> i32;
type ArgmaxFn =
    unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, *mut c_void, i32, i32) -> i32;
type QkvSegmentedFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const u8,
    *const u8,
    *const u8,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type VerifyAttnPrepareFn = unsafe extern "C" fn() -> i32;
type GateUpPostMmaFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type QkvSegmented5Fn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type MoeFfnPrefillFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const u8,
    *const u8,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
) -> i32;
type PrewarmFn = unsafe extern "C" fn(*mut c_void) -> i32;

struct FusedLib {
    _handle: usize,
    rms_norm: RmsNormFn,
    l2_clip: L2ClipFn,
    ar_mix: ArMixFn,
    sconv4_y: Sconv4YFn,
    sconv4_shift: Sconv4ShiftFn,
    sconv4_tail3: Sconv4Tail3Fn,
    gather_row: GatherRowFn,
    gqa_verify_attn: GqaVerifyAttnFn,
    softcap_swiglu: SoftcapSwiGluFn,
    moe_combine: MoeCombineFn,
    gate_pre: GatePreFn,
    gate_post: GatePostFn,
    f32_gemv_kn: F32GemvKnFn,
    f32_gemv_kn_p1: F32GemvKnP1Fn,
    ar_mix_4q: ArMix4QFn,
    gate_up_post: GateUpPostFn,
    moe_router: MoeRouterFn,
    argmax: ArgmaxFn,
    qkv_segmented: QkvSegmentedFn,
    qkv_segmented5: QkvSegmented5Fn,
    gate_up_post_mma: GateUpPostMmaFn,
    moe_ffn_prefill: MoeFfnPrefillFn,
    prewarm_fn: PrewarmFn,
    verify_attn_prepare: VerifyAttnPrepareFn,
}

static LIB: LazyLock<FusedLib> = LazyLock::new(|| {
    let path = std::env::var("RLX_CUDA_INK2_FUSED_LIB").unwrap_or_else(|_| {
        "/mnt/nvme/build/rlx-4090-neon7/prefill3-agy/lib/libink2_fused_ops_sm89.so".to_string()
    });
    let cpath = CString::new(path.as_str()).expect("invalid fused ops lib path");
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    assert!(
        !h.is_null(),
        "rlx-cuda: dlopen({path}) failed for ink2 fused ops"
    );
    macro_rules! sym {
        ($name:expr, $ty:ty) => {{
            let p = unsafe { dlsym(h, $name.as_ptr()) };
            assert!(!p.is_null(), "rlx-cuda: missing symbol in {path}");
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    eprintln!("[rlx-ink2-fused] loaded {path}");
    FusedLib {
        _handle: h as usize,
        rms_norm: sym!(c"ink2_launch_rms_norm", RmsNormFn),
        l2_clip: sym!(c"ink2_launch_l2_clip", L2ClipFn),
        ar_mix: sym!(c"ink2_launch_ar_mix", ArMixFn),
        sconv4_y: sym!(c"ink2_launch_sconv4_y", Sconv4YFn),
        gqa_verify_attn: sym!(c"ink2_launch_gqa_verify_attn", GqaVerifyAttnFn),
        sconv4_shift: sym!(c"ink2_launch_sconv4_shift", Sconv4ShiftFn),
        sconv4_tail3: sym!(c"ink2_launch_sconv4_tail3", Sconv4Tail3Fn),
        gather_row: sym!(c"ink2_launch_gather_row", GatherRowFn),
        softcap_swiglu: sym!(c"ink2_launch_softcap_swiglu", SoftcapSwiGluFn),
        moe_combine: sym!(c"ink2_launch_moe_combine", MoeCombineFn),
        gate_pre: sym!(c"ink2_launch_gate_pre", GatePreFn),
        gate_post: sym!(c"ink2_launch_gate_post", GatePostFn),
        f32_gemv_kn: sym!(c"ink2_launch_f32_gemv_kn", F32GemvKnFn),
        f32_gemv_kn_p1: sym!(c"ink2_launch_f32_gemv_kn_p1_only", F32GemvKnP1Fn),
        ar_mix_4q: sym!(c"ink2_launch_ar_mix_4q", ArMix4QFn),
        gate_up_post: sym!(c"ink2_launch_gate_up_post", GateUpPostFn),
        moe_router: sym!(c"ink2_launch_moe_router", MoeRouterFn),
        argmax: sym!(c"ink2_launch_argmax", ArgmaxFn),
        qkv_segmented: sym!(c"ink2_launch_qkv_segmented", QkvSegmentedFn),
        qkv_segmented5: sym!(c"ink2_launch_qkv_segmented5", QkvSegmented5Fn),
        gate_up_post_mma: sym!(c"ink2_launch_gate_up_post_mma", GateUpPostMmaFn),
        moe_ffn_prefill: sym!(c"ink2_launch_moe_ffn_prefill", MoeFfnPrefillFn),
        prewarm_fn: sym!(c"ink2_prewarm", PrewarmFn),
        verify_attn_prepare: sym!(c"ink2_verify_attn_prepare", VerifyAttnPrepareFn),
    }
});

/// Set the split-K verify-attention kernel's dynamic shared-memory opt-in.
///
/// Called at graph compilation, which is before any stream capture: the call is
/// a host-side device attribute, not a stream operation, and the kernel needs it
/// before its first launch. Idempotent, and a refusal is not fatal — the
/// single-pass kernel then runs instead.
/// Pre-load CUDA module symbols and warm the async pool before `exec`.
pub fn prewarm(stream: &Arc<CudaStream>) {
    let rc = unsafe { (LIB.prewarm_fn)(stream.cu_stream() as *mut c_void) };
    if rc != 0 {
        eprintln!("[rlx-ink2-fused] prewarm returned rc={rc}");
    }
}

pub fn prepare_verify_attn() {
    let rc = unsafe { (LIB.verify_attn_prepare)() };
    if rc != 0 {
        eprintln!(
            "[rlx-ink2-fused] split-K verify attention unavailable (shared-memory opt-in \
             refused); the single-pass kernel will run"
        );
    }
}

struct SharedScratch {
    _buf: CudaSlice<u8>,
    dev_ptr: u64,
}

static SCRATCH: OnceLock<Mutex<SharedScratch>> = OnceLock::new();
/// One shared scratch for every split-K fused op, sized for the widest row
/// block each consumer can take:
/// * `ink2.moe_router` pass 1 — `rows * 32` splits `* 128` experts `* 4 B`
/// * `ink2.f32_gemv_kn_p1` / `gate_up_post` — `rows * 64 * 64 * 4 B`
/// * `ink2.argmax` — `rows * 64` values plus `rows * 64` indices
/// * `ink2.gqa_verify_attn` pass 1 (Rung 7d-1 split-K) — `kv * split_k`
///   partials of `seq * groups` rows by `hd`, plus that many `m` and `l`:
///   `4 * 32 * 64 * (128 + 2) * 4 B = 4.3 MiB` for a 16-row verify block, and
///   the .so's own `INK2_VA_SCRATCH_BYTES` guard still caps that form at 8 MiB.
/// `FUSED_ROW_MAX` (4096) rows is what the row-parallel prefill raises the
/// router / gate-up-post scratch to: `4096 * 64 * 64 * 4 = 64 MiB`. The
/// buffer is allocated once, at first fused launch, before any capture, and
/// never grows — a capture replays against the same pointer.
const FUSED_SCRATCH_BYTES: usize = 64 << 20;

pub fn ensure_scratch(ctx: &Arc<CudaContext>) -> u64 {
    let mtx = SCRATCH.get_or_init(|| {
        let stream = ctx.default_stream();
        let buf = stream
            .alloc_zeros::<u8>(FUSED_SCRATCH_BYTES)
            .expect("rlx-cuda: failed to alloc ink2 fused scratch");
        let (dev_ptr, _guard) = buf.device_ptr(&stream);
        drop(_guard);
        Mutex::new(SharedScratch { _buf: buf, dev_ptr })
    });
    mtx.lock().unwrap().dev_ptr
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
    RmsNorm {
        rows: i32,
        d: i32,
        eps: f32,
        round_bf16: i32,
        has_w: bool,
    },
    /// `scale_rows` = distinct rows in `scale` (`heads` for `[seq, heads, hd]`,
    /// 0 when the clip has no scale). Row `r` uses `scale[r % scale_rows]` and
    /// `tau[r / scale_rows]`.
    L2Clip {
        rows: i32,
        d: i32,
        thr: f32,
        eps: f32,
        round_bf16: i32,
        has_scale: bool,
        has_tau: bool,
        scale_rows: i32,
    },
    ArMix {
        n_src: i32,
        d: i32,
        eps: f32,
        res_scale: f32,
        round_bf16: i32,
        has_norm: bool,
        rows: i32,
    },
    /// `rows` activation rows (a verify block's `seq`); `rows == 1` is decode.
    Sconv4Y {
        c: i32,
        heads: i32,
        round_bf16: i32,
        has_dyn: bool,
        has_res: bool,
        round_post: i32,
        rows: i32,
    },
    Sconv4Shift {
        c: i32,
    },
    /// The 3-row conv state of a padded final chunk:
    /// `[state ; x][real .. real+3]` with `real = IN_TAIL_POS[0]`.
    Sconv4Tail3 {
        c: i32,
        seq: i32,
    },
    /// `hidden[IN_TAIL_POS[1], :]` — the real last row of a padded chunk.
    GatherRow {
        h: i32,
    },
    /// Whole-block bias+sink GQA attention in one launch (see
    /// `k_ink2_gqa_verify_attn`): softmax over `keys` plus the sink logit, then
    /// the sigmoid gate, rounded where the graph rounds. Above
    /// `INK2_VA_MIN_KEYS` keys the launcher runs the split-K form instead
    /// (`k_ink2_gqa_verify_attn_p1` + `_p2`) against `scratch_ptr`; the result
    /// is the same up to f32 reduction order.
    GqaVerifyAttn {
        seq: i32,
        heads: i32,
        kv: i32,
        hd: i32,
        keys: i32,
        d_rel: i32,
        qk_scale: f32,
        round_probs: bool,
        round_out: bool,
        scratch_ptr: u64,
    },
    SoftcapSwiGlu {
        rows: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        round_bf16: i32,
        has_scale: bool,
    },
    /// `rows` activation rows (`seq`), one block-row each; `rows == 1` is the
    /// decode path.
    MoeCombine {
        tk: i32,
        h: i32,
        wts_off: i32,
        has_scale: bool,
        rows: i32,
    },
    GatePre {
        d: i32,
        eps: f32,
        round_bf16: i32,
        m_off: i32,
        rows: i32,
    },
    GatePost {
        d: i32,
    },
    F32GemvKn {
        k: i32,
        n: i32,
        round_bf16: i32,
        scratch_ptr: u64,
    },
    F32GemvKnP1 {
        k: i32,
        n: i32,
        scratch_ptr: u64,
        rows: i32,
    },
    ArMix4Q {
        d: i32,
        eps: f32,
        res_scale: f32,
        rows: i32,
    },
    GateUpPost {
        d: i32,
        r: i32,
        m_off: i32,
        from_scratch: i32,
        round_bf16: i32,
        scratch_ptr: u64,
        rows: i32,
    },
    MoeRouter {
        k: i32,
        e: i32,
        tk: i32,
        route_scale: f32,
        scratch_ptr: u64,
        rows: i32,
    },
    Argmax {
        n: i32,
        scratch_ptr: u64,
        rows: i32,
    },
    /// q / rel / gate against the same normalised stream, packed Q8_0 weights,
    /// one launch into `[rows, n_q + n_r + n_g]` (`INK2_QKV_SEGMENTED=1`).
    QkvSegmented {
        rows: i32,
        k: i32,
        n_q: i32,
        n_r: i32,
        n_g: i32,
        round_bf16: i32,
    },
    QkvSegmented5 {
        rows: i32,
        k: i32,
        n_q: i32,
        n_r: i32,
        n_g: i32,
        n_k: i32,
        n_v: i32,
        round_bf16: i32,
    },
    MoeFfnPrefill {
        seq: i32,
        h: i32,
        inter: i32,
        e: i32,
        tk: i32,
        wts_off: i32,
        is_q8: i32,
        round_bf16: i32,
        has_w13_s: bool,
        has_w2_s: bool,
        gate_cap: f32,
        up_cap: f32,
    },
}

pub fn launch(
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    kind: &Ink2FusedKind,
    in_byte_offs: &[u64],
    out_byte_off: u64,
) {
    let (base, _guard) = buffer.device_ptr(stream);
    let st = stream.cu_stream() as *mut c_void;
    let ptr = |i: usize| (base + in_byte_offs[i]) as *const f32;
    let out = (base + out_byte_off) as *mut f32;

    let rc = match *kind {
        Ink2FusedKind::RmsNorm {
            rows,
            d,
            eps,
            round_bf16,
            has_w,
        } => {
            let w = if has_w { ptr(1) } else { std::ptr::null() };
            unsafe { (LIB.rms_norm)(st, ptr(0), w, out, rows, d, eps, round_bf16) }
        }
        Ink2FusedKind::L2Clip {
            rows,
            d,
            thr,
            eps,
            round_bf16,
            has_scale,
            has_tau,
            scale_rows,
        } => {
            let mut idx = 1usize;
            let sc = if has_scale {
                let p = ptr(idx);
                idx += 1;
                p
            } else {
                std::ptr::null()
            };
            let tau = if has_tau { ptr(idx) } else { std::ptr::null() };
            unsafe {
                (LIB.l2_clip)(
                    st,
                    ptr(0),
                    sc,
                    tau,
                    out,
                    rows,
                    d,
                    thr,
                    eps,
                    round_bf16,
                    scale_rows,
                )
            }
        }
        Ink2FusedKind::ArMix {
            n_src,
            d,
            eps,
            res_scale,
            round_bf16,
            has_norm,
            rows,
        } => {
            let q = ptr(0);
            let norm = if has_norm { ptr(1) } else { std::ptr::null() };
            let s0 = if has_norm { 2usize } else { 1usize };
            let mut srcs = [std::ptr::null::<f32>(); 16];
            for i in 0..(n_src as usize) {
                srcs[i] = ptr(s0 + i);
            }
            unsafe {
                (LIB.ar_mix)(
                    st,
                    srcs.as_ptr(),
                    n_src,
                    q,
                    norm,
                    out,
                    d,
                    eps,
                    res_scale,
                    round_bf16,
                    rows,
                )
            }
        }
        Ink2FusedKind::Sconv4Y {
            c,
            heads,
            round_bf16,
            has_dyn,
            has_res,
            round_post,
            rows,
        } => {
            let mut idx = 3usize;
            let dyn_p = if has_dyn {
                let p = ptr(idx);
                idx += 1;
                p
            } else {
                std::ptr::null()
            };
            let res_p = if has_res { ptr(idx) } else { std::ptr::null() };
            unsafe {
                (LIB.sconv4_y)(
                    st,
                    ptr(0),
                    ptr(1),
                    ptr(2),
                    dyn_p,
                    res_p,
                    out,
                    c,
                    heads,
                    round_bf16,
                    round_post,
                    rows,
                )
            }
        }
        Ink2FusedKind::Sconv4Shift { c } => unsafe {
            (LIB.sconv4_shift)(st, ptr(0), ptr(1), out, c)
        },
        Ink2FusedKind::Sconv4Tail3 { c, seq } => unsafe {
            (LIB.sconv4_tail3)(st, ptr(0), ptr(1), ptr(2), out, c, seq)
        },
        Ink2FusedKind::GatherRow { h } => unsafe { (LIB.gather_row)(st, ptr(0), ptr(1), out, h) },
        Ink2FusedKind::GqaVerifyAttn {
            seq,
            heads,
            kv,
            hd,
            keys,
            d_rel,
            qk_scale,
            round_probs,
            round_out,
            scratch_ptr,
        } => {
            let rp = i32::from(round_probs);
            let ro = i32::from(round_out);
            let scratch = if scratch_ptr == 0 {
                std::ptr::null_mut()
            } else {
                scratch_ptr as *mut f32
            };
            unsafe {
                (LIB.gqa_verify_attn)(
                    st,
                    ptr(0),
                    ptr(1),
                    ptr(2),
                    ptr(3),
                    ptr(4),
                    ptr(5),
                    ptr(6),
                    ptr(7),
                    out,
                    scratch,
                    seq,
                    heads,
                    kv,
                    hd,
                    keys,
                    d_rel,
                    qk_scale,
                    rp,
                    ro,
                )
            }
        }
        Ink2FusedKind::SoftcapSwiGlu {
            rows,
            inter,
            gate_cap,
            up_cap,
            round_bf16,
            has_scale,
        } => {
            let ws = if has_scale { ptr(1) } else { std::ptr::null() };
            let ei = if has_scale { ptr(2) } else { std::ptr::null() };
            unsafe {
                (LIB.softcap_swiglu)(
                    st,
                    ptr(0),
                    out,
                    rows,
                    inter,
                    gate_cap,
                    up_cap,
                    round_bf16,
                    ws,
                    ei,
                )
            }
        }
        Ink2FusedKind::MoeCombine {
            tk,
            h,
            wts_off,
            has_scale,
            rows,
        } => {
            let ws = if has_scale { ptr(2) } else { std::ptr::null() };
            let ei = if has_scale { ptr(3) } else { std::ptr::null() };
            unsafe { (LIB.moe_combine)(st, ptr(0), ptr(1), out, tk, h, wts_off, ws, ei, rows) }
        }
        Ink2FusedKind::GatePre {
            d,
            eps,
            round_bf16,
            m_off,
            rows,
        } => unsafe { (LIB.gate_pre)(st, ptr(0), ptr(1), out, d, eps, round_bf16, m_off, rows) },
        Ink2FusedKind::GatePost { d } => unsafe {
            (LIB.gate_post)(st, ptr(0), ptr(1), ptr(2), ptr(3), out, d)
        },
        Ink2FusedKind::F32GemvKn {
            k,
            n,
            round_bf16,
            scratch_ptr,
        } => unsafe {
            (LIB.f32_gemv_kn)(
                st,
                ptr(0),
                ptr(1),
                out,
                scratch_ptr as *mut f32,
                k,
                n,
                round_bf16,
            )
        },
        Ink2FusedKind::F32GemvKnP1 {
            k,
            n,
            scratch_ptr,
            rows,
        } => unsafe {
            (LIB.f32_gemv_kn_p1)(st, ptr(0), ptr(1), scratch_ptr as *mut f32, k, n, rows)
        },
        Ink2FusedKind::ArMix4Q {
            d,
            eps,
            res_scale,
            rows,
        } => unsafe {
            (LIB.ar_mix_4q)(
                st,
                ptr(0),
                ptr(1),
                ptr(2),
                ptr(3),
                ptr(4),
                ptr(5),
                out,
                d,
                eps,
                res_scale,
                rows,
            )
        },
        Ink2FusedKind::GateUpPost {
            d,
            r,
            m_off,
            from_scratch,
            round_bf16,
            scratch_ptr,
            rows,
        } => {
            if from_scratch == 0 && rows > 16 && round_bf16 == 0 {
                unsafe {
                    (LIB.gate_up_post_mma)(
                        st,
                        ptr(0),
                        ptr(1),
                        ptr(2),
                        ptr(3),
                        ptr(4),
                        out,
                        d,
                        r,
                        m_off,
                        rows,
                    )
                }
            } else {
                let zeta = if from_scratch != 0 {
                    std::ptr::null()
                } else {
                    ptr(2)
                };
                let scratch = if from_scratch != 0 {
                    scratch_ptr as *const f32
                } else {
                    std::ptr::null()
                };
                unsafe {
                    (LIB.gate_up_post)(
                        st,
                        ptr(0),
                        ptr(1),
                        zeta,
                        ptr(3),
                        ptr(4),
                        out,
                        d,
                        r,
                        m_off,
                        scratch,
                        from_scratch,
                        round_bf16,
                        rows,
                    )
                }
            }
        }
        Ink2FusedKind::MoeRouter {
            k,
            e,
            tk,
            route_scale,
            scratch_ptr,
            rows,
        } => unsafe {
            (LIB.moe_router)(
                st,
                ptr(0),
                ptr(1),
                ptr(2),
                out,
                scratch_ptr as *mut f32,
                k,
                e,
                tk,
                route_scale,
                rows,
            )
        },
        Ink2FusedKind::Argmax {
            n,
            scratch_ptr,
            rows,
        } => unsafe { (LIB.argmax)(st, ptr(0), out, scratch_ptr as *mut c_void, n, rows) },
        Ink2FusedKind::QkvSegmented {
            rows,
            k,
            n_q,
            n_r,
            n_g,
            round_bf16,
        } => {
            let wp = |i: usize| (base + in_byte_offs[i]) as *const u8;
            unsafe {
                (LIB.qkv_segmented)(
                    st,
                    ptr(0),
                    wp(1),
                    wp(2),
                    wp(3),
                    out,
                    rows,
                    k,
                    n_q,
                    n_r,
                    n_g,
                    round_bf16,
                )
            }
        }
        Ink2FusedKind::QkvSegmented5 {
            rows,
            k,
            n_q,
            n_r,
            n_g,
            n_k,
            n_v,
            round_bf16,
        } => {
            let wp = |i: usize| (base + in_byte_offs[i]) as *const u8;
            unsafe {
                (LIB.qkv_segmented5)(
                    st,
                    ptr(0),
                    wp(1),
                    wp(2),
                    wp(3),
                    wp(4),
                    wp(5),
                    out,
                    rows,
                    k,
                    n_q,
                    n_r,
                    n_g,
                    n_k,
                    n_v,
                    round_bf16,
                )
            }
        }
        Ink2FusedKind::MoeFfnPrefill {
            seq,
            h,
            inter,
            e,
            tk,
            wts_off,
            is_q8,
            round_bf16,
            has_w13_s,
            has_w2_s,
            gate_cap,
            up_cap,
        } => {
            let wp = |i: usize| (base + in_byte_offs[i]) as *const u8;
            let mut idx = 5usize;
            let w13_s = if has_w13_s {
                let p = ptr(idx);
                idx += 1;
                p
            } else {
                std::ptr::null()
            };
            let w2_s = if has_w2_s { ptr(idx) } else { std::ptr::null() };
            unsafe {
                (LIB.moe_ffn_prefill)(
                    st,
                    ptr(0),
                    wp(1),
                    wp(2),
                    ptr(3),
                    ptr(4),
                    w13_s,
                    w2_s,
                    out,
                    seq,
                    h,
                    inter,
                    e,
                    tk,
                    wts_off,
                    is_q8,
                    round_bf16,
                    gate_cap,
                    up_cap,
                )
            }
        }
    };
    assert_eq!(rc, 0, "ink2 fused op launch failed with rc={rc}");
}
