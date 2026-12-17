// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-process CUDA context singleton.
//!
//! `cudarc::driver::CudaContext` owns the underlying CUcontext + the
//! default stream we use for every dispatch. We hold one in a static
//! `OnceLock`; if libcuda fails to load (e.g., when running on Mac),
//! the `OnceLock` resolves to `None` and `is_available()` reports false.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys as cublas_sys;
use cudarc::cublaslt::sys as cublaslt_sys;
use cudarc::cudnn::sys as cudnn_sys;
use cudarc::driver::{CudaContext, CudaSlice, DevicePtr};

/// Basalt `#1732`: cap CUDA per-thread stack at 768 B (vs 1024 B default,
/// saving ~32-48 MiB across high-SM parts like RTX 4090) before arena alloc.
pub const CUDA_STACK_LIMIT_BYTES: usize = 768;

/// Basalt `#1732`: minimal cuBLAS workspace (`:16:8` = 16 KiB × 8 = 128 KiB)
/// bound explicitly via `cublasSetWorkspace_v2` so cuBLAS does not lazily
/// allocate a 32-64 MiB internal pool on first GEMM.
pub const CUBLAS_MIN_WORKSPACE_BYTES: usize = 16 * 8 * 1024;

static CTX: OnceLock<Option<Arc<CudaContext>>> = OnceLock::new();
static BLAS: OnceLock<Option<Arc<Mutex<CudaBlas>>>> = OnceLock::new();
static BLAS_WORKSPACE: OnceLock<Option<Arc<Mutex<CudaSlice<u8>>>>> = OnceLock::new();
static BLAS_LT_HANDLE: OnceLock<Option<usize>> = OnceLock::new();
static DNN_HANDLE: OnceLock<Option<usize>> = OnceLock::new();

/// Initialise (once) and return the CUDA context Arc, or `None` if the
/// driver couldn't be loaded. cudarc unconditionally panics when the
/// `dynamic-loading` path can't find `libcuda`, so we wrap the call in
/// `catch_unwind` to treat that as "no driver available" instead of a
/// process-level failure. Lets the crate run on Mac and any other host
/// without CUDA — useful for compile-check + IR-lowering unit tests.
pub fn cuda_context() -> Option<Arc<CudaContext>> {
    CTX.get_or_init(|| {
        // Suppress the libcuda-load panic message on stderr — there's
        // no way to dampen a panic's print, but we silence the default
        // panic hook for the duration of this attempt so a missing
        // driver doesn't generate stderr spam during cargo test.
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| CudaContext::new(0)));
        std::panic::set_hook(prev);
        match result {
            Ok(Ok(ctx)) => {
                apply_stack_limit(&ctx);
                Some(ctx)
            }
            _ => None,
        }
    })
    .clone()
}

fn apply_stack_limit(ctx: &CudaContext) {
    use cudarc::driver::sys;
    if ctx.bind_to_thread().is_ok() {
        let _ = unsafe {
            sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_STACK_SIZE, CUDA_STACK_LIMIT_BYTES)
        };
    }
}

/// Lowercase PCI BDF (e.g. `"0000:c1:00.0"`) resolved via `cuDeviceGetPCIBusId`.
pub fn pci_bus_id(ctx: &CudaContext) -> Option<String> {
    use cudarc::driver::sys;
    let mut buf = [0u8; 64];
    let r = unsafe {
        sys::cuDeviceGetPCIBusId(
            buf.as_mut_ptr() as *mut std::ffi::c_char,
            buf.len() as std::ffi::c_int,
            ctx.cu_device(),
        )
    };
    if r != sys::CUresult::CUDA_SUCCESS {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = std::str::from_utf8(&buf[..end]).ok()?;
    let norm = rlx_ir::vram_sysfs::normalize_pci_bdf(s);
    (!norm.is_empty()).then_some(norm)
}

/// Physical VRAM `(free_bytes, total_bytes)` for `ctx`:
/// checks Linux PCI sysfs first (when exposed), then `cuMemGetInfo_v2`,
/// then NVML by PCI BDF.
pub fn vram_free_total_bytes(ctx: &CudaContext) -> Option<(u64, u64)> {
    let bdf = pci_bus_id(ctx);
    if let Some(ref b) = bdf
        && let Some(info) = rlx_ir::query_pci_vram(b)
    {
        return Some((info.free_bytes(), info.total_bytes));
    }
    if ctx.bind_to_thread().is_ok()
        && let Ok((free, total)) = cudarc::driver::result::mem_get_info()
        && total > 0
    {
        return Some((free as u64, total as u64));
    }
    if let Some(ref b) = bdf
        && let Some((free, total)) = crate::nvml::memory_info_by_pci_bus_id(b)
        && total > 0
    {
        return Some((free, total));
    }
    None
}

/// Pure check against `(free_bytes, total_bytes)` — shared by `check_vram_fit`
/// and offline CPU unit tests.
pub fn check_vram_fit_with_free(
    label: &str,
    free_bytes: u64,
    total_bytes: u64,
    requested_bytes: u64,
    headroom_bytes: u64,
) -> Result<(), String> {
    let need = requested_bytes.saturating_add(headroom_bytes);
    if need > free_bytes {
        let used = total_bytes.saturating_sub(free_bytes);
        return Err(format!(
            "physical VRAM check failed on {label}: need {:.2} MiB (alloc {:.2} MiB + headroom {:.2} MiB) > free {:.2} MiB (used {:.2} / total {:.2} MiB)",
            need as f64 / (1024.0 * 1024.0),
            requested_bytes as f64 / (1024.0 * 1024.0),
            headroom_bytes as f64 / (1024.0 * 1024.0),
            free_bytes as f64 / (1024.0 * 1024.0),
            used as f64 / (1024.0 * 1024.0),
            total_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    Ok(())
}

/// Guard an upcoming VRAM allocation against physical VRAM exhaustion.
/// Controlled by `RLX_CUDA_VRAM_GUARD` (default ON; set `0` to disable).
pub fn check_vram_fit(
    ctx: &CudaContext,
    requested_bytes: u64,
    headroom_bytes: u64,
) -> Result<(), String> {
    if rlx_ir::env::var("RLX_CUDA_VRAM_GUARD").as_deref() == Some("0") {
        return Ok(());
    }
    let Some((free, total)) = vram_free_total_bytes(ctx) else {
        return Ok(());
    };
    let label = pci_bus_id(ctx).unwrap_or_else(|| format!("cuda:{}", ctx.ordinal()));
    check_vram_fit_with_free(&label, free, total, requested_bytes, headroom_bytes)
}

/// cuBLAS handle bound to the same default stream as the context. Wrapped
/// in a `Mutex` because cuBLAS calls aren't `Sync` even though our usage
/// is single-threaded; the Mutex makes the static safe to share.
///
/// Binds a minimal `:16:8` (`CUBLAS_MIN_WORKSPACE_BYTES` = 128 KiB) device
/// workspace via `cublasSetWorkspace_v2` (Basalt `#1732`) unless the user
/// explicitly configured `CUBLAS_WORKSPACE_CONFIG`, avoiding cuBLAS's default
/// 32-64 MiB lazy pool allocation per handle.
pub fn cuda_blas() -> Option<Arc<Mutex<CudaBlas>>> {
    BLAS.get_or_init(|| {
        let ctx = cuda_context()?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(Arc::clone(&stream)).ok()?;
        if std::env::var_os("CUBLAS_WORKSPACE_CONFIG").is_none()
            && let Some(ws_arc) = BLAS_WORKSPACE
                .get_or_init(|| {
                    stream
                        .alloc_zeros::<u8>(CUBLAS_MIN_WORKSPACE_BYTES)
                        .ok()
                        .map(|buf| Arc::new(Mutex::new(buf)))
                })
                .as_ref()
            && let Ok(ws_guard) = ws_arc.lock()
        {
            let (ws_ptr, _sync) = ws_guard.device_ptr(&stream);
            unsafe {
                let _ = cublas_sys::cublasSetWorkspace_v2(
                    *blas.handle(),
                    ws_ptr as *mut std::ffi::c_void,
                    CUBLAS_MIN_WORKSPACE_BYTES,
                );
            }
        }
        Some(Arc::new(Mutex::new(blas)))
    })
    .clone()
}

/// cuBLASLt handle (raw `cublasLtHandle_t` cast to `usize` for `OnceLock`
/// compatibility — the type is `*mut cublasLtContext`, not `Send`/`Sync`
/// by default but our usage is single-threaded). Lazily created; returns
/// `None` if the driver isn't available or handle creation fails.
pub fn cuda_blas_lt_handle() -> Option<cublaslt_sys::cublasLtHandle_t> {
    BLAS_LT_HANDLE
        .get_or_init(|| {
            let _ctx = cuda_context()?;
            let handle = cudarc::cublaslt::result::create_handle().ok()?;
            Some(handle as usize)
        })
        .map(|h| h as cublaslt_sys::cublasLtHandle_t)
}

/// Best-effort preload of a real libcudnn so cudarc's soname-based loader binds
/// to it even when cuDNN is present only via a pip/conda wheel
/// (`nvidia-cudnn-cuXX`) or PyTorch, rather than on the system loader path — a
/// very common setup. The pip cuDNN carries `RPATH=$ORIGIN`, so `dlopen`-ing
/// `libcudnn.so.9` by its full path auto-resolves the sub-libs
/// (`libcudnn_cnn`, `_ops`, …) and `cublas` from the sibling wheel dirs; no
/// `LD_LIBRARY_PATH` juggling required. Without this, cudarc dlopens the bare
/// soname, misses the wheel, and every convolution falls to the ~10× slower
/// im2col path. Search order: `RLX_CUDNN_DIR` (explicit override) →
/// `$CONDA_PREFIX`/`$VIRTUAL_ENV` (`lib/` + pip `site-packages/nvidia/cudnn/lib`)
/// → `$LD_LIBRARY_PATH`. No-op when none is found (cudarc then reports cuDNN
/// unavailable and we keep the graceful im2col fallback), or when a system
/// cuDNN is already on the path (this only *adds* a discovery route).
#[cfg(unix)]
fn preload_real_cudnn() {
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    use std::path::PathBuf;

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = rlx_ir::env::var("RLX_CUDNN_DIR") {
        dirs.push(PathBuf::from(d));
    }
    for var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        if let Ok(p) = rlx_ir::env::read(var) {
            let lib = PathBuf::from(&p).join("lib");
            // pip installs land in <prefix>/lib/pythonX.Y/site-packages/nvidia/cudnn/lib
            if let Ok(rd) = std::fs::read_dir(&lib) {
                for e in rd.flatten() {
                    dirs.push(e.path().join("site-packages/nvidia/cudnn/lib"));
                }
            }
            dirs.push(lib);
        }
    }
    // Failsafe discovery when cuDNN is only under $HOME (pip --user wheels,
    // or a manual unpack like ~/cudnn13/nvidia/cudnn/lib) — without this,
    // every conv silently falls to the ~10× slower im2col path.
    if let Ok(home) = std::env::var("HOME") {
        let home = PathBuf::from(home);
        if let Ok(rd) = std::fs::read_dir(home.join(".local/lib")) {
            for e in rd.flatten() {
                dirs.push(e.path().join("site-packages/nvidia/cudnn/lib"));
            }
        }
        if let Ok(rd) = std::fs::read_dir(&home) {
            for e in rd.flatten() {
                let name = e.file_name();
                let n = name.to_string_lossy();
                if n.starts_with("cudnn") {
                    dirs.push(e.path().join("nvidia/cudnn/lib"));
                    dirs.push(e.path().join("lib"));
                }
            }
        }
    }
    if let Ok(lp) = std::env::var("LD_LIBRARY_PATH") {
        dirs.extend(lp.split(':').filter(|s| !s.is_empty()).map(PathBuf::from));
    }

    for dir in &dirs {
        for name in ["libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"] {
            let full = dir.join(name);
            if full.is_file() {
                // SAFETY: dlopen of a discovered cuDNN; leaked so it stays resident
                // for cudarc's subsequent soname load to bind against.
                unsafe {
                    if let Ok(lib) = Library::open(Some(&full), RTLD_NOW | RTLD_GLOBAL) {
                        std::mem::forget(lib);
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(not(unix))]
fn preload_real_cudnn() {}

/// cuDNN handle bound to the default stream. Same usize-cast trick as
/// cuda_blas_lt_handle for `OnceLock` compatibility. Returns `None` if
/// libcudnn isn't loadable or handle creation fails (graceful fallback
/// to the custom direct-convolution kernels in that case).
///
/// Wrapped in `catch_unwind` for the same reason `cuda_context` is:
/// cudarc's `dynamic-loading` path panics rather than returns `Err`
/// when libcudnn can't be `dlopen`'d, so we have to catch the panic
/// to keep `is_available()` behaviour clean on hosts without cuDNN.
pub fn cuda_dnn_handle() -> Option<cudnn_sys::cudnnHandle_t> {
    DNN_HANDLE
        .get_or_init(|| {
            let ctx = cuda_context()?;
            preload_real_cudnn();
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                let handle = cudarc::cudnn::result::create_handle().ok()?;
                unsafe {
                    let stream = ctx.default_stream();
                    cudarc::cudnn::result::set_stream(
                        handle,
                        stream.cu_stream() as cudnn_sys::cudaStream_t,
                    )
                    .ok()?;
                }
                Some(handle as usize)
            }));
            std::panic::set_hook(prev);
            result.ok().flatten()
        })
        .map(|h| h as cudnn_sys::cudnnHandle_t)
}

const CONV3D_PATH_NONE: u8 = 0;
const CONV3D_PATH_CUDNN: u8 = 1;
const CONV3D_PATH_KERNEL: u8 = 2;
static LAST_CONV3D_PATH: AtomicU8 = AtomicU8::new(CONV3D_PATH_NONE);

/// Record which Conv3d dispatch path ran (for parity tests).
pub(crate) fn record_conv3d_path(used_cudnn: bool) {
    LAST_CONV3D_PATH.store(
        if used_cudnn {
            CONV3D_PATH_CUDNN
        } else {
            CONV3D_PATH_KERNEL
        },
        Ordering::Relaxed,
    );
}

/// Last `Step::Conv3d` path: `"cudnn"` or `"kernel"`.
pub fn last_conv3d_path() -> Option<&'static str> {
    match LAST_CONV3D_PATH.load(Ordering::Relaxed) {
        CONV3D_PATH_CUDNN => Some("cudnn"),
        CONV3D_PATH_KERNEL => Some("kernel"),
        _ => None,
    }
}

const CT3D_PATH_NONE: u8 = 0;
const CT3D_PATH_CUDNN: u8 = 1;
const CT3D_PATH_KERNEL: u8 = 2;
static LAST_CT3D_PATH: AtomicU8 = AtomicU8::new(CT3D_PATH_NONE);

/// Record which ConvTranspose3d dispatch path ran (for parity tests).
pub(crate) fn record_conv_transpose3d_path(used_cudnn: bool) {
    LAST_CT3D_PATH.store(
        if used_cudnn {
            CT3D_PATH_CUDNN
        } else {
            CT3D_PATH_KERNEL
        },
        Ordering::Relaxed,
    );
}

/// Last `Step::ConvTranspose3d` path: `"cudnn"` or `"kernel"`.
pub fn last_conv_transpose3d_path() -> Option<&'static str> {
    match LAST_CT3D_PATH.load(Ordering::Relaxed) {
        CT3D_PATH_CUDNN => Some("cudnn"),
        CT3D_PATH_KERNEL => Some("kernel"),
        _ => None,
    }
}

const CONV3D_BWD_PATH_NONE: u8 = 0;
const CONV3D_BWD_PATH_CUDNN: u8 = 1;
const CONV3D_BWD_PATH_KERNEL: u8 = 2;
static LAST_CONV3D_BWD_PATH: AtomicU8 = AtomicU8::new(CONV3D_BWD_PATH_NONE);

/// Record which Conv3dBackward* dispatch path ran (for parity tests).
pub(crate) fn record_conv3d_bwd_path(used_cudnn: bool) {
    LAST_CONV3D_BWD_PATH.store(
        if used_cudnn {
            CONV3D_BWD_PATH_CUDNN
        } else {
            CONV3D_BWD_PATH_KERNEL
        },
        Ordering::Relaxed,
    );
}

/// Last `Step::Conv3dBackwardInput` / `Conv3dBackwardWeight` path.
pub fn last_conv3d_bwd_path() -> Option<&'static str> {
    match LAST_CONV3D_BWD_PATH.load(Ordering::Relaxed) {
        CONV3D_BWD_PATH_CUDNN => Some("cudnn"),
        CONV3D_BWD_PATH_KERNEL => Some("kernel"),
        _ => None,
    }
}

pub const CUBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
// cuDNN conv scratch, shared once per process. Works with the
// fastest-algo-that-fits selection in `backend.rs` (`pick_conv_*_algo`): that
// alone stops the old im2col cliff (IMPLICIT_GEMM needs ~0 workspace, so a
// fitting algo always exists). This larger 256 MiB budget (was 32 MiB — too
// small for the fastest algo at batch ≥ 512) additionally lets a *faster* algo
// (Winograd/FFT/GEMM) fit at large batch instead of a slower low-workspace one.
// Still negligible against modern GPU VRAM.
pub const CUDNN_WORKSPACE_BYTES: usize = 256 * 1024 * 1024;

static BLAS_LT_WORKSPACE: OnceLock<Option<Arc<Mutex<CudaSlice<u8>>>>> = OnceLock::new();
static DNN_WORKSPACE: OnceLock<Option<Arc<Mutex<CudaSlice<u8>>>>> = OnceLock::new();

/// Shared cuBLASLt scratch (4 MiB). Allocated once per process on first conv/matmul use.
pub fn cuda_blas_lt_workspace() -> Option<Arc<Mutex<CudaSlice<u8>>>> {
    BLAS_LT_WORKSPACE
        .get_or_init(|| {
            cuda_blas_lt_handle()?;
            let ctx = cuda_context()?;
            ctx.default_stream()
                .alloc_zeros::<u8>(CUBLASLT_WORKSPACE_BYTES)
                .ok()
                .map(|buf| Arc::new(Mutex::new(buf)))
        })
        .clone()
}

/// Shared cuDNN scratch (32 MiB). Allocated once per process on first conv use.
pub fn cuda_dnn_workspace() -> Option<Arc<Mutex<CudaSlice<u8>>>> {
    DNN_WORKSPACE
        .get_or_init(|| {
            cuda_dnn_handle()?;
            let ctx = cuda_context()?;
            ctx.default_stream()
                .alloc_zeros::<u8>(CUDNN_WORKSPACE_BYTES)
                .ok()
                .map(|buf| Arc::new(Mutex::new(buf)))
        })
        .clone()
}

/// Stable label for calibration cache keys.
pub fn device_name() -> Option<String> {
    cuda_context().map(|_| "cuda-0".to_string())
}

/// CUDA version the installed driver supports, `(major, minor)` — e.g.
/// `(13, 1)`. `None` without a working driver. The crate's symbol floor is
/// 12.3 (`cuda-12030` in Cargo.toml); `cargo rlx doctor` flags anything older.
pub fn driver_version() -> Option<(u32, u32)> {
    use cudarc::driver::sys;
    cuda_context()?;
    let mut v: std::ffi::c_int = 0;
    // SAFETY: plain out-parameter query; the driver is initialised above.
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        sys::cuDriverGetVersion(&mut v)
    }))
    .ok()?;
    (r == sys::CUresult::CUDA_SUCCESS).then_some(((v / 1000) as u32, ((v % 1000) / 10) as u32))
}

/// Version of the NVRTC library kernels are JIT-compiled with. `None` when
/// libnvrtc cannot be loaded (cudarc's dynamic loader panics; caught here).
pub fn nvrtc_version() -> Option<(u32, u32)> {
    use cudarc::nvrtc::sys;
    let (mut major, mut minor): (std::ffi::c_int, std::ffi::c_int) = (0, 0);
    // SAFETY: two out-parameters, no other state.
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        sys::nvrtcVersion(&mut major, &mut minor)
    }))
    .ok()?;
    (r == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS).then_some((major as u32, minor as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_fit_guard_allows_within_free_and_rejects_overflow() {
        let gib = 1024 * 1024 * 1024u64;
        assert!(
            check_vram_fit_with_free("0000:c1:00.0", 20 * gib, 24 * gib, 18 * gib, gib).is_ok()
        );
        let err = check_vram_fit_with_free(
            "0000:c1:00.0",
            16 * gib,
            24 * gib,
            16 * gib,
            512 * 1024 * 1024,
        )
        .unwrap_err();
        assert!(err.contains("0000:c1:00.0"));
        assert!(err.contains("physical VRAM check failed"));
    }

    #[test]
    fn basalt_1732_stack_and_cublas_pool_constants_are_minimal() {
        assert_eq!(CUDA_STACK_LIMIT_BYTES, 768);
        assert_eq!(CUBLAS_MIN_WORKSPACE_BYTES, 128 * 1024);
    }
}
