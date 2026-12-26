// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metal device discovery + capabilities.

use crate::mtl::{CommandQueue, Device, MTLResourceOptions};
use std::sync::OnceLock;

/// Detected Metal device properties (read once at startup).
pub struct MetalDevice {
    pub device: Device,
    pub queue: CommandQueue,
    pub name: String,
    pub registry_id: u64,
    /// Recommended max working set size (bytes).
    pub max_working_set: u64,
    /// Whether the device has unified memory (true on Apple Silicon).
    pub has_unified_memory: bool,
}

impl MetalDevice {
    fn new() -> Option<Self> {
        ensure_no_app_nap();
        let device = Device::system_default()?;
        let queue = device.new_command_queue();
        let name = device.name().to_string();
        let registry_id = device.registry_id();
        let max_working_set = device.recommended_max_working_set_size();
        let has_unified_memory = device.has_unified_memory();
        Some(Self {
            device,
            queue,
            name,
            registry_id,
            max_working_set,
            has_unified_memory,
        })
    }

    /// Allocate a shared (CPU+GPU accessible) buffer. On Apple Silicon
    /// unified memory, this is zero-copy.
    pub fn alloc_shared(&self, bytes: usize) -> crate::mtl::Buffer {
        let buf = self
            .device
            .new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
        // A Shared buffer is backed by physical RAM at creation. When the request
        // exceeds `maxBufferLength` or free memory, Metal returns a nil-backed
        // buffer (`contents()` == NULL) instead of erroring — and the zero-fill
        // below would then segfault on a NULL write. Fail loudly with the limit.
        if bytes > 0 && buf.contents().is_null() {
            panic!(
                "rlx-metal: failed to allocate a {:.2} GB shared buffer \
                 (maxBufferLength {:.2} GB, likely out of free RAM). \
                 Lower the stage size or shard the arena.",
                bytes as f64 / 1e9,
                self.device.max_buffer_length() as f64 / 1e9,
            );
        }
        // Metal `new_buffer` leaves contents undefined. Ops that read unwritten
        // arena regions (e.g. conv halo padding) would otherwise pick up
        // per-process garbage — a nondeterminism / correctness bug. Shared
        // storage is CPU-visible, so zero it cheaply up front.
        if bytes > 0 {
            unsafe {
                std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes);
            }
        }
        if rlx_ir::env::var_os("RLX_METAL_DEBUG").is_some() && bytes > 1 << 30 {
            eprintln!(
                "[rlx-metal] alloc_shared {:.2} GB (maxBufferLength {:.2} GB) → length {:.2} GB",
                bytes as f64 / 1e9,
                self.device.max_buffer_length() as f64 / 1e9,
                buf.length() as f64 / 1e9,
            );
        }
        buf
    }

    /// Allocate a shared (CPU+GPU accessible) buffer without eager CPU zero-fill.
    ///
    /// Safe only for buffers completely initialized by the caller before GPU
    /// reads (e.g. packed weight buffers written via `set_param`), where an
    /// eager `write_bytes(..., 0, bytes)` would fault 17+ GiB into dirty
    /// `PhysMem` upfront while macOS VM already zero-fills fresh anonymous
    /// pages on demand. `alloc_shared` keeps the zero-fill for arenas that read
    /// unwritten regions (conv halo padding).
    pub fn alloc_shared_no_zero(&self, bytes: usize) -> crate::mtl::Buffer {
        let buf = self
            .device
            .new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
        if bytes > 0 && buf.contents().is_null() {
            panic!(
                "rlx-metal: failed to allocate a {:.2} GB shared buffer \
                 (maxBufferLength {:.2} GB, likely out of free RAM). \
                 Lower the stage size or shard the arena.",
                bytes as f64 / 1e9,
                self.device.max_buffer_length() as f64 / 1e9,
            );
        }
        if rlx_ir::env::var_os("RLX_METAL_DEBUG").is_some() && bytes > 1 << 30 {
            eprintln!(
                "[rlx-metal] alloc_shared_no_zero {:.2} GB (maxBufferLength {:.2} GB) → length {:.2} GB",
                bytes as f64 / 1e9,
                self.device.max_buffer_length() as f64 / 1e9,
                buf.length() as f64 / 1e9,
            );
        }
        buf
    }

    /// Allocate a private (GPU-only) buffer. Lower latency for GPU access.
    pub fn alloc_private(&self, bytes: usize) -> crate::mtl::Buffer {
        self.device
            .new_buffer(bytes as u64, MTLResourceOptions::StorageModePrivate)
    }
}

// SAFETY: Metal command queues are thread-safe per Apple docs;
// the Device + Queue are Send/Sync via metal-rs's foreign-types wrappers.
unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

/// Get or initialize the global Metal device singleton.
pub fn metal_device() -> Option<&'static MetalDevice> {
    static DEVICE: OnceLock<Option<MetalDevice>> = OnceLock::new();
    DEVICE.get_or_init(MetalDevice::new).as_ref()
}

/// Block until the process-global command queue is idle.
///
/// Call after dropping compiled graphs or on GPU fault recovery so later
/// submissions are not rejected with `SubmissionsIgnored`.
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
pub fn drain_command_queue() {
    if let Some(dev) = metal_device() {
        let cb = dev.queue.new_command_buffer();
        cb.commit();
        cb.wait_until_completed();
    }
}

#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
pub fn drain_command_queue() {}

#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
static KEEPWARM_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
static LAST_QUEUE_ACTIVITY_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
static KEEPWARM_STARTED: OnceLock<()> = OnceLock::new();

/// Record Metal command queue activity and, when `RLX_METAL_KEEPWARM_MS` > 0,
/// launch the background idle keep-warm ping once.
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
pub(crate) fn touch_queue_activity() {
    use std::sync::atomic::Ordering;
    let epoch = KEEPWARM_EPOCH.get_or_init(std::time::Instant::now);
    let now_ms = epoch.elapsed().as_millis() as u64;
    LAST_QUEUE_ACTIVITY_MS.store(now_ms, Ordering::Relaxed);
    KEEPWARM_STARTED.get_or_init(|| {
        let interval_ms = rlx_ir::env::var("RLX_METAL_KEEPWARM_MS")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        if interval_ms == 0 {
            return;
        }
        let step_ms = interval_ms.clamp(25, 5000);
        let _ = std::thread::Builder::new()
            .name("rlx-metal-keepwarm".to_string())
            .spawn(move || {
                let Some(dev) = metal_device() else {
                    return;
                };
                let src = dev.alloc_shared(4);
                let dst = dev.alloc_shared(4);
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(step_ms));
                    let elapsed = epoch.elapsed().as_millis() as u64;
                    let last = LAST_QUEUE_ACTIVITY_MS.load(Ordering::Relaxed);
                    if elapsed.saturating_sub(last) >= step_ms {
                        crate::mtl::autoreleasepool(|| {
                            let cb = dev.queue.new_command_buffer();
                            let blit = cb.new_blit_command_encoder();
                            blit.copy_from_buffer(&src, 0, &dst, 0, 4);
                            blit.end_encoding();
                            cb.commit();
                            cb.wait_until_completed();
                        });
                        let done_ms = epoch.elapsed().as_millis() as u64;
                        LAST_QUEUE_ACTIVITY_MS.store(done_ms, Ordering::Relaxed);
                    }
                }
            });
    });
}

#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
pub(crate) fn touch_queue_activity() {}

/// True if a Metal device is available on this system.
pub fn has_metal_device() -> bool {
    metal_device().is_some()
}

/// Prevent macOS App Nap from throttling long-running Metal inference servers
/// (`NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical`).
/// Opt-out: `RLX_METAL_ALLOW_APP_NAP=1`.
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
fn ensure_no_app_nap() {
    use objc::runtime::{Class, Object};
    use objc::{msg_send, sel, sel_impl};
    static APP_NAP_TOKEN: OnceLock<usize> = OnceLock::new();
    if rlx_ir::env::flag("RLX_METAL_ALLOW_APP_NAP") {
        return;
    }
    APP_NAP_TOKEN.get_or_init(|| {
        crate::mtl::autoreleasepool(|| unsafe {
            let Some(pi_cls) = Class::get("NSProcessInfo") else {
                return 0;
            };
            let Some(ns_cls) = Class::get("NSString") else {
                return 0;
            };
            let proc_info: *mut Object = msg_send![pi_cls, processInfo];
            if proc_info.is_null() {
                return 0;
            }
            let reason_bytes = "rlx-metal sustained inference";
            let alloc: *mut Object = msg_send![ns_cls, alloc];
            let reason: *mut Object = msg_send![
                alloc,
                initWithBytes: reason_bytes.as_ptr() as *const std::ffi::c_void
                       length: reason_bytes.len()
                     encoding: 4usize
            ];
            // NSActivityUserInitiatedAllowingIdleSystemSleep (0x00EFFFFF)
            // | NSActivityLatencyCritical (0xFF00000000)
            let options: u64 = 0x00EF_FFFFu64 | 0xFF_0000_0000u64;
            let token: *mut Object = msg_send![
                proc_info,
                beginActivityWithOptions: options
                                  reason: reason
            ];
            let _: () = msg_send![reason, release];
            if token.is_null() {
                return 0;
            }
            let _: *mut Object = msg_send![token, retain];
            token as usize
        })
    });
}

#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
fn ensure_no_app_nap() {}
