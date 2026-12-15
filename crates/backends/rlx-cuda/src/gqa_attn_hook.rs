//! Fused Bias+Sink GQA Decode Attention hook (`libkreg_gqa_attn_ada-sm89.so`).
//! Zero internal allocations during capture/replay; 100% `cudaGraph` capture-safe
//! with runtime `*d_kv_len` updated via 4-byte `cudaMemcpyAsync` before replay.

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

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

struct GqaLib {
    _handle: usize,
    launch: LaunchFn,
    scratch_fn: ScratchFn,
}

static LIB: LazyLock<GqaLib> = LazyLock::new(|| {
    let path = std::env::var("RLX_CUDA_GQA_ATTN_LIB").unwrap_or_else(|_| {
        "/mnt/nvme/build/rlx-frontier-kreg-attn/libkreg_gqa_attn_ada-sm89.so".to_string()
    });
    let cpath = CString::new(path.as_str()).expect("invalid GQA lib path");
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    assert!(
        !h.is_null(),
        "rlx-cuda: dlopen({path}) failed for GQA attn provider"
    );
    let launch_sym = unsafe { dlsym(h, c"rlx_gqa_decode_attn_launch".as_ptr()) };
    let scratch_sym = unsafe { dlsym(h, c"rlx_gqa_decode_attn_scratch_bytes".as_ptr()) };
    assert!(
        !launch_sym.is_null() && !scratch_sym.is_null(),
        "rlx-cuda: missing rlx_gqa_decode_attn_* symbols in {path}"
    );
    eprintln!("[rlx-gqa-attn] loaded {path}");
    GqaLib {
        _handle: h as usize,
        launch: unsafe { std::mem::transmute::<*mut c_void, LaunchFn>(launch_sym) },
        scratch_fn: unsafe { std::mem::transmute::<*mut c_void, ScratchFn>(scratch_sym) },
    }
});

/// Single shared device scratch buffer (399,360 B for 32 splits, 24 hq, 128 hd),
/// allocated ONCE at compile time (before any graph capture) and reused across all 48 visits.
struct SharedScratch {
    _buf: CudaSlice<u8>,
    dev_ptr: u64,
    bytes: u64,
}

static SCRATCH: OnceLock<Mutex<SharedScratch>> = OnceLock::new();

pub fn ensure_scratch(ctx: &Arc<CudaContext>, num_splits: u32, hq: u32, hd: u32) -> (u64, u64) {
    let want = unsafe { (LIB.scratch_fn)(num_splits, hq, hd) };
    let mtx = SCRATCH.get_or_init(|| {
        let stream = ctx.default_stream();
        let buf = stream
            .alloc_zeros::<u8>(want as usize)
            .expect("rlx-cuda: failed to alloc GQA scratch");
        let (dev_ptr, _guard) = buf.device_ptr(&stream);
        drop(_guard);
        Mutex::new(SharedScratch {
            _buf: buf,
            dev_ptr,
            bytes: want,
        })
    });
    let guard = mtx.lock().unwrap();
    assert!(
        guard.bytes >= want,
        "rlx-cuda: GQA scratch {} < required {}",
        guard.bytes,
        want
    );
    (guard.dev_ptr, guard.bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn launch(
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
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
    let (base, _guard) = buffer.device_ptr(stream);
    let desc = KregGqaDecodeAttnDesc {
        abi_version: KREG_GQA_ATTN_ABI_VERSION,
        flags,
        hq,
        hkv,
        hd,
        num_splits: 32,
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
    };
    let rc = unsafe { (LIB.launch)(&desc, stream.cu_stream() as *mut c_void) };
    assert_eq!(
        rc, 0,
        "rlx_gqa_decode_attn_launch failed with kreg_status={rc}"
    );
}
