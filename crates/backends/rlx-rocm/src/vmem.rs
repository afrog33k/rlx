// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared device-resident parameters via HIP virtual memory (`hipMem*` VMM).
//!
//! Mirrors `rlx-cuda/src/vmem.rs`: sibling executables compiled within the same
//! sharing scope (prefill chunk + decode buckets) map the same physical GGUF
//! parameter allocations into each executable's single contiguous VA range,
//! keeping private activations separate while holding only ONE physical copy of
//! the weights in VRAM.
//!
//! Opt-in via `RLX_ROCM_SHARED_PARAMS=1` (and a non-zero scope from
//! [`set_scope`] / [`set_scope_from_label`]); otherwise every executable gets a
//! private arena.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::hip::{
    HIP_MEM_ACCESS_FLAGS_PROT_READWRITE, HIP_MEM_ALLOCATION_GRANULARITY_RECOMMENDED,
    HIP_MEM_ALLOCATION_TYPE_PINNED, HIP_MEM_HANDLE_TYPE_NONE, HIP_MEM_LOCATION_TYPE_DEVICE,
    HipDeviceptr, HipError, HipMemAccessDesc, HipMemAllocationProp, HipMemGenericAllocationHandle,
    HipMemLocation, HipRuntime,
};

fn alloc_prop(device: i32) -> HipMemAllocationProp {
    let mut prop: HipMemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = HIP_MEM_ALLOCATION_TYPE_PINNED;
    prop.requested_handle_type = HIP_MEM_HANDLE_TYPE_NONE;
    prop.location = HipMemLocation {
        type_: HIP_MEM_LOCATION_TYPE_DEVICE,
        id: device,
    };
    prop
}

/// Driver-recommended allocation granularity (typically 2 MiB on gfx1201).
pub fn granularity(rt: &HipRuntime, device: i32) -> Result<usize, HipError> {
    let Some(get_gran) = rt.hip_mem_get_allocation_granularity else {
        return Err(HipError(999));
    };
    let prop = alloc_prop(device);
    let mut gran: usize = 0;
    let r = unsafe { get_gran(&mut gran, &prop, HIP_MEM_ALLOCATION_GRANULARITY_RECOMMENDED) };
    r.ok()?;
    if gran == 0 {
        return Err(HipError(1));
    }
    Ok(gran)
}

#[inline]
fn round_up(v: usize, to: usize) -> usize {
    if to == 0 { v } else { v.div_ceil(to) * to }
}

/// A physical VMM allocation. Handles are driver-refcounted; releasing drops our
/// reference while mappings remain valid until unmapped.
struct PhysMem {
    rt: Arc<HipRuntime>,
    handle: HipMemGenericAllocationHandle,
    bytes: usize,
}

unsafe impl Send for PhysMem {}
unsafe impl Sync for PhysMem {}

impl PhysMem {
    fn new(rt: &Arc<HipRuntime>, device: i32, bytes: usize, gran: usize) -> Result<Self, HipError> {
        let Some(create_fn) = rt.hip_mem_create else {
            return Err(HipError(999));
        };
        let bytes = round_up(bytes.max(1), gran);
        let prop = alloc_prop(device);
        let mut handle: HipMemGenericAllocationHandle = std::ptr::null_mut();
        unsafe { create_fn(&mut handle, bytes, &prop, 0) }.ok()?;
        Ok(Self {
            rt: Arc::clone(rt),
            handle,
            bytes,
        })
    }
}

impl Drop for PhysMem {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Some(release_fn) = self.rt.hip_mem_release
        {
            unsafe {
                let _ = release_fn(self.handle);
            }
        }
    }
}

/// Physical blocks an arena should map, captured at arena creation.
#[derive(Clone)]
pub struct RegionSnapshot {
    blocks: Vec<(usize, usize /* handle addr */, usize)>,
    pub committed: usize,
}

/// Growable, name-addressed parameter region shared across executables on a device.
pub struct SharedParamRegion {
    rt: Arc<HipRuntime>,
    device: i32,
    gran: usize,
    blocks: Vec<(usize, PhysMem)>,
    committed: usize,
    layout: HashMap<(String, usize), usize>,
    cursor: usize,
    uploaded: HashSet<(String, usize)>,
}

impl SharedParamRegion {
    fn new(rt: &Arc<HipRuntime>, device: i32) -> Result<Self, HipError> {
        if rt.hip_mem_create.is_none()
            || rt.hip_mem_release.is_none()
            || rt.hip_mem_address_reserve.is_none()
            || rt.hip_mem_address_free.is_none()
            || rt.hip_mem_map.is_none()
            || rt.hip_mem_unmap.is_none()
            || rt.hip_mem_set_access.is_none()
            || rt.hip_mem_get_allocation_granularity.is_none()
        {
            return Err(HipError(999));
        }
        Ok(Self {
            gran: granularity(rt, device)?,
            rt: Arc::clone(rt),
            device,
            blocks: Vec::new(),
            committed: 0,
            layout: HashMap::new(),
            cursor: 0,
            uploaded: HashSet::new(),
        })
    }

    fn ensure_capacity(&mut self, need: usize) -> Result<(), HipError> {
        while self.committed < need {
            const CHUNK: usize = 64 * 1024 * 1024;
            let want = (need - self.committed).max(CHUNK.min(need)).max(self.gran);
            let block = PhysMem::new(&self.rt, self.device, want, self.gran)?;
            let bytes = block.bytes;
            self.blocks.push((self.committed, block));
            self.committed += bytes;
        }
        Ok(())
    }

    pub fn slot(&mut self, name: &str, bytes: usize) -> Result<usize, HipError> {
        let key = (name.to_string(), bytes);
        if let Some(off) = self.layout.get(&key) {
            return Ok(*off);
        }
        SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let off = round_up(self.cursor, 256);
        self.ensure_capacity(off + bytes)?;
        self.layout.insert(key, off);
        self.cursor = off + bytes;
        Ok(off)
    }

    pub fn claim_upload(&mut self, name: &str, bytes: usize) -> bool {
        self.uploaded.insert((name.to_string(), bytes))
    }

    pub fn snapshot(&self) -> RegionSnapshot {
        RegionSnapshot {
            blocks: self
                .blocks
                .iter()
                .map(|(off, b)| (*off, b.handle as usize, b.bytes))
                .collect(),
            committed: self.committed,
        }
    }
}

type Registry = Mutex<HashMap<(i32, u64), SharedParamRegion>>;
static REGIONS: OnceLock<Registry> = OnceLock::new();

pub fn with_region<R>(
    rt: &Arc<HipRuntime>,
    device: i32,
    scope: u64,
    f: impl FnOnce(&mut SharedParamRegion) -> R,
) -> Result<R, HipError> {
    let reg = REGIONS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard: MutexGuard<'_, HashMap<(i32, u64), SharedParamRegion>> = reg
        .lock()
        .expect("rlx-rocm: shared-param registry poisoned");
    let key = (device, scope);
    if let std::collections::hash_map::Entry::Vacant(slot) = guard.entry(key) {
        slot.insert(SharedParamRegion::new(rt, device)?);
    }
    Ok(f(guard.get_mut(&key).expect("just inserted")))
}

static SCOPE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_scope(scope: u64) {
    SCOPE.store(scope, std::sync::atomic::Ordering::SeqCst);
}

pub fn scope() -> u64 {
    SCOPE.load(std::sync::atomic::Ordering::SeqCst)
}

pub fn set_scope_from_label(label: &str) {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in label.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    set_scope(h | 1);
}

/// One executable's VA range: `[ shared params | private activations ]` or
/// `[ private activations | shared params ]` when `params_high` is set.
pub struct VirtualArena {
    rt: Arc<HipRuntime>,
    va: HipDeviceptr,
    total: usize,
    pub act_base: usize,
    pub param_base: usize,
    pub act_bytes: usize,
}

unsafe impl Send for VirtualArena {}
unsafe impl Sync for VirtualArena {}

impl VirtualArena {
    pub fn new(
        rt: &Arc<HipRuntime>,
        device: i32,
        snap: &RegionSnapshot,
        act_bytes: usize,
    ) -> Result<Self, HipError> {
        Self::build(rt, device, snap, act_bytes, false)
    }

    pub fn new_params_high(
        rt: &Arc<HipRuntime>,
        device: i32,
        snap: &RegionSnapshot,
        act_bytes: usize,
    ) -> Result<Self, HipError> {
        Self::build(rt, device, snap, act_bytes, true)
    }

    fn build(
        rt: &Arc<HipRuntime>,
        device: i32,
        snap: &RegionSnapshot,
        act_bytes: usize,
        params_high: bool,
    ) -> Result<Self, HipError> {
        let reserve_fn = rt.hip_mem_address_reserve.ok_or(HipError(999))?;
        let free_fn = rt.hip_mem_address_free.ok_or(HipError(999))?;
        let map_fn = rt.hip_mem_map.ok_or(HipError(999))?;
        let unmap_fn = rt.hip_mem_unmap.ok_or(HipError(999))?;
        let access_fn = rt.hip_mem_set_access.ok_or(HipError(999))?;

        let gran = granularity(rt, device)?;
        let act_bytes = round_up(act_bytes.max(1), gran);
        let total = snap.committed + act_bytes;
        let act_base = if params_high { 0 } else { snap.committed };
        let param_base = if params_high { act_bytes } else { 0 };

        let mut va: HipDeviceptr = 0;
        unsafe { reserve_fn(&mut va, total, gran, std::ptr::null_mut(), 0) }.ok()?;
        let unwind = |e: HipError, mapped_blocks: usize, mapped_act: bool| {
            unsafe {
                if mapped_act {
                    let _ = unmap_fn(va + act_base as u64, act_bytes);
                }
                if mapped_blocks > 0 {
                    let _ = unmap_fn(va + param_base as u64, mapped_blocks);
                }
                let _ = free_fn(va, total);
            }
            e
        };

        let mut mapped = 0usize;
        for (off, handle_addr, bytes) in &snap.blocks {
            let dst = va + (param_base + *off) as u64;
            let r = unsafe { map_fn(dst, *bytes, 0, *handle_addr as *mut c_void, 0) };
            if let Err(e) = r.ok() {
                return Err(unwind(e, mapped, false));
            }
            mapped = off + bytes;
        }

        let act = match PhysMem::new(rt, device, act_bytes, gran) {
            Ok(p) => p,
            Err(e) => return Err(unwind(e, mapped, false)),
        };
        let r = unsafe { map_fn(va + act_base as u64, act_bytes, 0, act.handle, 0) };
        if let Err(e) = r.ok() {
            return Err(unwind(e, mapped, false));
        }
        drop(act);

        let access = HipMemAccessDesc {
            location: HipMemLocation {
                type_: HIP_MEM_LOCATION_TYPE_DEVICE,
                id: device,
            },
            flags: HIP_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let r = unsafe { access_fn(va, total, &access, 1) };
        if let Err(e) = r.ok() {
            return Err(unwind(e, mapped, true));
        }

        Ok(Self {
            rt: Arc::clone(rt),
            va,
            total,
            act_base,
            param_base,
            act_bytes,
        })
    }

    #[inline]
    pub fn device_ptr(&self) -> HipDeviceptr {
        self.va
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total
    }
}

impl Drop for VirtualArena {
    fn drop(&mut self) {
        if let (Some(unmap_fn), Some(free_fn)) =
            (self.rt.hip_mem_unmap, self.rt.hip_mem_address_free)
        {
            unsafe {
                let _ = unmap_fn(self.va, self.total);
                let _ = free_fn(self.va, self.total);
            }
        }
    }
}

static SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn slots_allocated() -> usize {
    SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}

static OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_enabled_for_test(on: bool) {
    OVERRIDE.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::SeqCst);
}

pub fn enabled() -> bool {
    if scope() == 0 {
        return false;
    }
    match OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => true,
        2 => false,
        _ => rlx_ir::env::flag("RLX_ROCM_SHARED_PARAMS"),
    }
}
