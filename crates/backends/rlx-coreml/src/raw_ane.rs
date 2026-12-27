// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Experimental raw Apple Neural Engine (ANE) execution via private
// `AppleNeuralEngine.framework` SPI (`_ANEInMemoryModel`, `_ANERequest`,
// `IOSurface`, and M2 Ultra dual-die `kANEFAneInstanceHint` affinity).
//
// UNPUBLISHED / EXPERIMENTAL: uses undocumented Apple private selectors
// verified on macOS 27.2; guarded behind `feature = "experimental-raw-ane"`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;

use half::f16;
use half::slice::HalfFloatSliceExt;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2::{msg_send, sel};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

use crate::{CoremlError, Result};

type IOSurfaceRef = *mut c_void;

const RTLD_NOW: c_int = 2;
const K_IOSURFACE_LOCK_READ_ONLY: u32 = 0x0000_0001;
const QOS_BACKGROUND_OR_DEFAULT: u32 = 21;

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: *const c_void;
    static kIOSurfaceHeight: *const c_void;
    static kIOSurfaceBytesPerElement: *const c_void;
    static kIOSurfaceBytesPerRow: *const c_void;
    static kIOSurfaceAllocSize: *const c_void;
    static kIOSurfacePixelFormat: *const c_void;

    fn IOSurfaceCreate(properties: *const c_void) -> IOSurfaceRef;
    fn IOSurfaceLock(buffer: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(buffer: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(buffer: IOSurfaceRef) -> *mut c_void;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    fn NSTemporaryDirectory() -> *mut NSString;
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
}

fn ensure_ane_framework() -> Result<()> {
    static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    let res = INIT.get_or_init(|| {
        let path = c"/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err("dlopen(AppleNeuralEngine.framework) returned null".into());
        }
        for name in [
            c"_ANEInMemoryModelDescriptor",
            c"_ANEInMemoryModel",
            c"_ANEIOSurfaceObject",
            c"_ANERequest",
        ] {
            if AnyClass::get(name).is_none() {
                return Err(format!("missing private ANE class: {}", name.to_string_lossy()));
            }
        }
        Ok(())
    });
    res.clone().map_err(CoremlError::Runtime)
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Fast SIMD-accelerated batch conversion from `f32` to IEEE-754 binary16 (`u16` bits).
///
/// Uses `half::slice::HalfFloatSliceExt` (hardware NEON `fcvtn` on Apple Silicon aarch64,
/// F16C/AVX on x86_64) with a safe scalar fallback if unaligned or big-endian.
#[inline]
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f32_to_f16_slice length mismatch: src={} dst={}",
        src.len(),
        dst.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `half::f16` is `#[repr(transparent)]` over `u16` (size 2, align 2);
        // any bit pattern is valid and little-endian representation matches `u16`.
        let (head, mid, tail) = unsafe { dst.align_to_mut::<f16>() };
        if head.is_empty() && tail.is_empty() {
            mid.convert_from_f32_slice(src);
            return;
        }
    }
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = f16::from_f32(v).to_bits();
    }
}

/// Fast SIMD-accelerated batch conversion from IEEE-754 binary16 (`u16` bits) to `f32`.
///
/// Uses `half::slice::HalfFloatSliceExt` (hardware NEON `fcvtl` on Apple Silicon aarch64,
/// F16C/AVX on x86_64) with a safe scalar fallback if unaligned or big-endian.
#[inline]
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f16_to_f32_slice length mismatch: src={} dst={}",
        src.len(),
        dst.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `half::f16` is `#[repr(transparent)]` over `u16` (size 2, align 2);
        // any bit pattern is valid and little-endian representation matches `u16`.
        let (head, mid, tail) = unsafe { src.align_to::<f16>() };
        if head.is_empty() && tail.is_empty() {
            mid.convert_to_f32_slice(dst);
            return;
        }
    }
    for (o, &bits) in dst.iter_mut().zip(src.iter()) {
        *o = f16::from_bits(bits).to_f32();
    }
}

/// ANE die affinity hint passed via `kANEFAneInstanceHint` on Apple M-series Ultra chips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AneInstanceHint {
    /// Let the ANE driver schedule freely (no affinity dictionary entry).
    Auto,
    /// Pin execution to ANE Die 1 (`kANEFAneInstanceHint = 1`).
    Die1,
    /// Pin execution to ANE Die 2 (`kANEFAneInstanceHint = 2`).
    Die2,
}

impl AneInstanceHint {
    #[inline]
    pub const fn as_raw(self) -> i32 {
        match self {
            Self::Auto => 0,
            Self::Die1 => 1,
            Self::Die2 => 2,
        }
    }
}

/// Identifies an input or output `IOSurface` owned by a [`RawAneModel`] or [`RawAneMultiModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceSlot {
    Input(usize),
    Output(usize),
}

/// Snapshot metadata for a 16 KiB-aligned `IOSurface` suitable for UMA zero-copy
/// sharing with Metal (`MTLDevice::newBufferWithBytesNoCopy`).
#[derive(Debug, Clone, Copy)]
pub struct RawAneSurfaceView {
    pub base_ptr: *mut u8,
    pub alloc_bytes: usize,
    pub dims4: [usize; 4],
    pub layout: SurfaceLayout,
}

/// Any compiled raw ANE model executable concurrently across dies.
pub trait AneEvaluable: Sync {
    fn eval_ane(&self) -> Result<()>;
}

/// Evaluate two ANE models concurrently across Die 1 and Die 2 using
/// `std::thread::scope` (Die 2 on a scoped worker thread, Die 1 on the calling
/// thread to avoid extra spawn/barrier latency). Returns `(die1_ms, die2_ms)`.
pub fn eval_parallel_two_dies<A: AneEvaluable, B: AneEvaluable>(
    die1: &A,
    die2: &B,
) -> Result<(f64, f64)> {
    std::thread::scope(|s| {
        let h2 = s.spawn(|| {
            let t = Instant::now();
            die2.eval_ane()?;
            Ok::<f64, CoremlError>(t.elapsed().as_secs_f64() * 1e3)
        });
        let t1 = Instant::now();
        let r1 = die1.eval_ane().map(|()| t1.elapsed().as_secs_f64() * 1e3);
        let r2 = h2
            .join()
            .map_err(|_| CoremlError::Runtime("ANE die2 eval thread panicked".into()))?;
        Ok((r1?, r2?))
    })
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn ns_error_msg(err: *mut AnyObject) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    unsafe {
        let desc: Retained<NSString> = msg_send![err, localizedDescription];
        desc.to_string()
    }
}

/// CoreML/MIL `weight.bin` builder (64-byte header + 64-byte aligned tensor entries).
pub struct MilBlobBuilder {
    bytes: Vec<u8>,
    entries: u32,
}

impl MilBlobBuilder {
    pub fn new(capacity_hint: usize) -> Self {
        let mut bytes = Vec::with_capacity(capacity_hint.max(128));
        bytes.resize(64, 0u8);
        bytes[4] = 2; // format version 2
        Self { bytes, entries: 0 }
    }

    pub fn add_entry(&mut self, dtype_code: u32, payload_len: usize) -> (u64, usize) {
        let header_off = self.bytes.len();
        let data_off = header_off + 64;
        let padded = align_up(payload_len, 64);
        self.bytes.resize(data_off + padded, 0u8);
        self.bytes[header_off..header_off + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        self.bytes[header_off + 4..header_off + 8].copy_from_slice(&dtype_code.to_le_bytes());
        self.bytes[header_off + 8..header_off + 16]
            .copy_from_slice(&(payload_len as u64).to_le_bytes());
        self.bytes[header_off + 16..header_off + 24]
            .copy_from_slice(&(data_off as u64).to_le_bytes());
        self.entries += 1;
        self.bytes[0..4].copy_from_slice(&self.entries.to_le_bytes());
        (header_off as u64, data_off)
    }

    pub fn add_f16(&mut self, vals: &[f32]) -> u64 {
        let (hdr, data_off) = self.add_entry(1, vals.len() * 2);
        for (i, &v) in vals.iter().enumerate() {
            let bits = f16::from_f32(v).to_bits().to_le_bytes();
            let pos = data_off + i * 2;
            self.bytes[pos..pos + 2].copy_from_slice(&bits);
        }
        hdr
    }

    pub fn add_f16_from_bf16(&mut self, bf16_bytes: &[u8]) -> u64 {
        assert!(bf16_bytes.len() % 2 == 0);
        let len = bf16_bytes.len() / 2;
        let (hdr, data_off) = self.add_entry(1, len * 2);
        for i in 0..len {
            let bits_bf16 = u16::from_le_bytes([bf16_bytes[i * 2], bf16_bytes[i * 2 + 1]]);
            let val = bf16_to_f32(bits_bf16);
            let bits_f16 = f16::from_f32(val).to_bits().to_le_bytes();
            let pos = data_off + i * 2;
            self.bytes[pos..pos + 2].copy_from_slice(&bits_f16);
        }
        hdr
    }

    pub fn add_i8_from_bf16_rows(&mut self, bf16_bytes: &[u8], rows: usize, cols: usize) -> (u64, u64) {
        self.add_i8_from_bf16_col_slice(bf16_bytes, rows, cols, 0, cols)
    }

    pub fn add_f16_from_bf16_col_slice(
        &mut self,
        bf16_bytes: &[u8],
        rows: usize,
        full_cols: usize,
        col_start: usize,
        shard_cols: usize,
    ) -> u64 {
        assert_eq!(bf16_bytes.len(), rows * full_cols * 2);
        assert!(col_start + shard_cols <= full_cols);
        let (hdr, data_off) = self.add_entry(1, rows * shard_cols * 2);
        for r in 0..rows {
            let src_row_base = r * full_cols + col_start;
            let dst_row_base = r * shard_cols;
            for c in 0..shard_cols {
                let s_idx = (src_row_base + c) * 2;
                let bits_bf16 = u16::from_le_bytes([bf16_bytes[s_idx], bf16_bytes[s_idx + 1]]);
                let bits_f16 = f16::from_f32(bf16_to_f32(bits_bf16)).to_bits().to_le_bytes();
                let pos = data_off + (dst_row_base + c) * 2;
                self.bytes[pos..pos + 2].copy_from_slice(&bits_f16);
            }
        }
        hdr
    }

    pub fn add_i8_from_bf16_col_slice(
        &mut self,
        bf16_bytes: &[u8],
        rows: usize,
        full_cols: usize,
        col_start: usize,
        shard_cols: usize,
    ) -> (u64, u64) {
        assert_eq!(bf16_bytes.len(), rows * full_cols * 2);
        assert!(col_start + shard_cols <= full_cols);
        let n = rows * shard_cols;
        let (data_hdr, data_off) = self.add_entry(4, n);
        let (scale_hdr, scale_off) = self.add_entry(1, rows * 2);
        for r in 0..rows {
            let src_row_base = r * full_cols + col_start;
            let dst_row_base = r * shard_cols;
            let mut max_abs = 0.0f32;
            for c in 0..shard_cols {
                let idx = (src_row_base + c) * 2;
                let v = bf16_to_f32(u16::from_le_bytes([bf16_bytes[idx], bf16_bytes[idx + 1]])).abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            let raw_scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1e-6 };
            let scale_f16 = f16::from_f32(raw_scale);
            let scale_val = scale_f16.to_f32();
            let inv_scale = if scale_val > 0.0 { 1.0 / scale_val } else { 0.0 };
            let s_bits = scale_f16.to_bits().to_le_bytes();
            self.bytes[scale_off + r * 2..scale_off + r * 2 + 2].copy_from_slice(&s_bits);
            for c in 0..shard_cols {
                let idx = (src_row_base + c) * 2;
                let v = bf16_to_f32(u16::from_le_bytes([bf16_bytes[idx], bf16_bytes[idx + 1]]));
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                self.bytes[data_off + dst_row_base + c] = q as u8;
            }
        }
        (data_hdr, scale_hdr)
    }

    pub fn add_f16_pattern(&mut self, len: usize, seed: u32, scale: f32) -> u64 {
        let (hdr, data_off) = self.add_entry(1, len * 2);
        let mag = scale * 0.125;
        let p0 = f16::from_f32(mag).to_bits().to_le_bytes();
        let p1 = f16::from_f32(-mag).to_bits().to_le_bytes();
        for i in 0..len {
            let pos = data_off + i * 2;
            let h = (i as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(2246822519);
            let bits = if ((h >> 16) & 1) == 0 { p0 } else { p1 };
            self.bytes[pos..pos + 2].copy_from_slice(&bits);
        }
        hdr
    }

    pub fn add_i8_with_scales(&mut self, rows: usize, cols: usize, seed: u32) -> (u64, u64) {
        let n = rows * cols;
        let (data_hdr, data_off) = self.add_entry(4, n);
        let pos_v = (((seed % 11) + 3) as i8) as u8;
        let neg_v = (-(((seed % 11) + 3) as i8)) as u8;
        for i in 0..n {
            let h = (i as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(2246822519);
            self.bytes[data_off + i] = if ((h >> 16) & 1) == 0 { pos_v } else { neg_v };
        }
        let (scale_hdr, scale_off) = self.add_entry(1, rows * 2);
        let s_bits = f16::from_f32(0.0003).to_bits().to_le_bytes();
        for r in 0..rows {
            let pos = scale_off + r * 2;
            self.bytes[pos..pos + 2].copy_from_slice(&s_bits);
        }
        (data_hdr, scale_hdr)
    }

    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn fmt_shape(dims: &[usize]) -> String {
    let mut s = String::from("[");
    for (i, &d) in dims.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{d}");
    }
    s.push(']');
    s
}

/// Text MIL v1.3 program builder matching Apple's ANE compiler contract.
pub struct MilProgramBuilder {
    header: String,
    body: String,
    blob: MilBlobBuilder,
    next_id: usize,
    next_const: usize,
    out_var: String,
}

impl MilProgramBuilder {
    pub fn new(in_name: &str, in_shape: [usize; 4], capacity_hint: usize) -> Self {
        let mut header = String::with_capacity(512);
        header.push_str(
            "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n",
        );
        let _ = writeln!(
            header,
            "    func main<ios18>(tensor<fp16, [{}, {}, {}, {}]> {in_name}) {{",
            in_shape[0], in_shape[1], in_shape[2], in_shape[3]
        );
        Self {
            header,
            body: String::with_capacity(64 * 1024),
            blob: MilBlobBuilder::new(capacity_hint),
            next_id: 0,
            next_const: 0,
            out_var: in_name.to_string(),
        }
    }

    pub fn new_multi(func_name: &str, inputs: &[(&str, &[usize])], capacity_hint: usize) -> Self {
        let mut header = String::with_capacity(1024);
        header.push_str(
            "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n",
        );
        let _ = write!(header, "    func {func_name}<ios18>(");
        for (i, (name, shape)) in inputs.iter().enumerate() {
            if i > 0 {
                header.push_str(", ");
            }
            let _ = write!(header, "tensor<fp16, {}> {name}", fmt_shape(shape));
        }
        header.push_str(") {\n");
        Self {
            header,
            body: String::with_capacity(256 * 1024),
            blob: MilBlobBuilder::new(capacity_hint),
            next_id: 0,
            next_const: 0,
            out_var: String::new(),
        }
    }

    fn fresh_var(&mut self) -> String {
        self.next_id += 1;
        format!("v{}", self.next_id)
    }

    fn fresh_const(&mut self) -> String {
        self.next_const += 1;
        format!("c{}", self.next_const)
    }

    fn emit_const_ints(&mut self, vals: &[i32]) -> String {
        let name = self.fresh_const();
        let _ = write!(
            self.body,
            "        tensor<int32, [{}]> {name} = const()[name = string(\"{name}\"), val = tensor<int32, [{}]>([",
            vals.len(),
            vals.len()
        );
        for (i, v) in vals.iter().enumerate() {
            if i > 0 {
                self.body.push_str(", ");
            }
            let _ = write!(self.body, "{v}");
        }
        self.body.push_str("])];\n");
        name
    }

    fn emit_const_int(&mut self, val: i32) -> String {
        let name = self.fresh_const();
        let _ = writeln!(
            self.body,
            "        int32 {name} = const()[name = string(\"{name}\"), val = int32({val})];"
        );
        name
    }

    fn emit_const_str(&mut self, val: &str) -> String {
        let name = self.fresh_const();
        let _ = writeln!(
            self.body,
            "        string {name} = const()[name = string(\"{name}\"), val = string(\"{val}\")];"
        );
        name
    }

    fn emit_const_bool(&mut self, val: bool) -> String {
        let name = self.fresh_const();
        let b = if val { "true" } else { "false" };
        let _ = writeln!(
            self.body,
            "        bool {name} = const()[name = string(\"{name}\"), val = bool({b})];"
        );
        name
    }

    fn emit_const_scalar_f16(&mut self, val: f32) -> String {
        let name = self.fresh_const();
        let _ = writeln!(
            self.body,
            "        fp16 {name} = const()[name = string(\"{name}\"), val = fp16({val:e})];"
        );
        name
    }

    fn emit_const_scalar_f32(&mut self, val: f32) -> String {
        let name = self.fresh_const();
        let _ = writeln!(
            self.body,
            "        fp32 {name} = const()[name = string(\"{name}\"), val = fp32({val:e})];"
        );
        name
    }

    pub fn emit_const_f16_vals(&mut self, dims: &[usize], vals: &[f32]) -> String {
        let off = self.blob.add_f16(vals);
        self.emit_const_blob_f16(dims, off)
    }

    pub fn emit_const_blob_f16(&mut self, dims: &[usize], off: u64) -> String {
        let name = self.fresh_var();
        let sh = fmt_shape(dims);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {name} = const()[name = string(\"{name}\"), val = tensor<fp16, {sh}>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({off})))];"
        );
        name
    }

    pub fn emit_blob_f16_from_bf16(&mut self, dims: &[usize], bf16_bytes: &[u8]) -> String {
        let expected: usize = dims.iter().product();
        assert_eq!(bf16_bytes.len(), expected * 2);
        let off = self.blob.add_f16_from_bf16(bf16_bytes);
        self.emit_const_blob_f16(dims, off)
    }

    pub fn emit_weight_1x1_from_bf16(
        &mut self,
        co: usize,
        ci: usize,
        bf16_bytes: &[u8],
        int8: bool,
    ) -> String {
        self.emit_weight_1x1_from_bf16_col_slice(co, ci, 0, ci, bf16_bytes, int8)
    }

    pub fn emit_weight_1x1_from_bf16_col_slice(
        &mut self,
        co: usize,
        full_ci: usize,
        col_start: usize,
        shard_ci: usize,
        bf16_bytes: &[u8],
        int8: bool,
    ) -> String {
        let name = self.fresh_var();
        if int8 {
            let (data_off, scale_off) = self
                .blob
                .add_i8_from_bf16_col_slice(bf16_bytes, co, full_ci, col_start, shard_ci);
            let _ = writeln!(
                self.body,
                "        tensor<fp16, [{co}, {shard_ci}, 1, 1]> {name} = constexpr_blockwise_shift_scale(data = tensor<int8, [{co}, {shard_ci}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({data_off}))), scale = tensor<fp16, [{co}, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({scale_off}))))[name = string(\"{name}\")];"
            );
        } else {
            let off = self
                .blob
                .add_f16_from_bf16_col_slice(bf16_bytes, co, full_ci, col_start, shard_ci);
            let _ = writeln!(
                self.body,
                "        tensor<fp16, [{co}, {shard_ci}, 1, 1]> {name} = const()[name = string(\"{name}\"), val = tensor<fp16, [{co}, {shard_ci}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({off})))];"
            );
        }
        name
    }

    pub fn emit_weight_1x1(&mut self, co: usize, ci: usize, int8: bool, seed: u32) -> String {
        let name = self.fresh_var();
        if int8 {
            let (data_off, scale_off) = self.blob.add_i8_with_scales(co, ci, seed);
            let _ = writeln!(
                self.body,
                "        tensor<fp16, [{co}, {ci}, 1, 1]> {name} = constexpr_blockwise_shift_scale(data = tensor<int8, [{co}, {ci}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({data_off}))), scale = tensor<fp16, [{co}, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({scale_off}))))[name = string(\"{name}\")];"
            );
        } else {
            let off = self.blob.add_f16_pattern(co * ci, seed, 0.004);
            let _ = writeln!(
                self.body,
                "        tensor<fp16, [{co}, {ci}, 1, 1]> {name} = const()[name = string(\"{name}\"), val = tensor<fp16, [{co}, {ci}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({off})))];"
            );
        }
        name
    }

    pub fn conv1x1(&mut self, x: &str, w: &str, co: usize, seq: usize) -> String {
        let cd = self.emit_const_ints(&[1, 1]);
        let cg = self.emit_const_int(1);
        let cp = self.emit_const_ints(&[0, 0, 0, 0]);
        let cpt = self.emit_const_str("valid");
        let cs = self.emit_const_ints(&[1, 1]);
        let out = self.fresh_var();
        let _ = writeln!(
            self.body,
            "        tensor<fp16, [1, {co}, 1, {seq}]> {out} = conv(dilations = {cd}, groups = {cg}, pad = {cp}, pad_type = {cpt}, strides = {cs}, weight = {w}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn binary(&mut self, op: &str, x: &str, y: &str, c: usize, seq: usize) -> String {
        let out = self.fresh_var();
        let _ = writeln!(
            self.body,
            "        tensor<fp16, [1, {c}, 1, {seq}]> {out} = {op}(x = {x}, y = {y})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn sigmoid(&mut self, x: &str, c: usize, seq: usize) -> String {
        let out = self.fresh_var();
        let _ = writeln!(
            self.body,
            "        tensor<fp16, [1, {c}, 1, {seq}]> {out} = sigmoid(x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn silu(&mut self, x: &str, c: usize, seq: usize) -> String {
        let sig = self.sigmoid(x, c, seq);
        self.binary("mul", x, &sig, c, seq)
    }

    pub fn slice_channels(&mut self, x: &str, start: usize, len: usize, seq: usize) -> String {
        let begin = self.emit_const_ints(&[0, start as i32, 0, 0]);
        let size = self.emit_const_ints(&[1, len as i32, 1, seq as i32]);
        let out = self.fresh_var();
        let _ = writeln!(
            self.body,
            "        tensor<fp16, [1, {len}, 1, {seq}]> {out} = slice_by_size(begin = {begin}, size = {size}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn finish(mut self, out_var: &str) -> (String, Vec<u8>) {
        self.out_var = out_var.to_string();
        let mut program = self.header;
        program.push_str(&self.body);
        let _ = writeln!(program, "    }} -> ({});\n}}", self.out_var);
        (program, self.blob.finish())
    }

    pub fn finish_multi(self, outs: &[&str]) -> (String, Vec<u8>) {
        let mut program = self.header;
        program.push_str(&self.body);
        program.push_str("    } -> (");
        for (i, o) in outs.iter().enumerate() {
            if i > 0 {
                program.push_str(", ");
            }
            program.push_str(o);
        }
        program.push_str(");\n}\n");
        (program, self.blob.finish())
    }

    pub fn binary_shaped(&mut self, op: &str, x: &str, y: &str, out_shape: &[usize]) -> String {
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = {op}(x = {x}, y = {y})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn binary_scalar_f16(&mut self, op: &str, x: &str, y: f32, out_shape: &[usize]) -> String {
        let c = self.emit_const_scalar_f16(y);
        self.binary_shaped(op, x, &c, out_shape)
    }

    pub fn unary_shaped(&mut self, op: &str, x: &str, out_shape: &[usize]) -> String {
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = {op}(x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn rsqrt_shaped(&mut self, x: &str, eps: f32, out_shape: &[usize]) -> String {
        let e = self.emit_const_scalar_f32(eps);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = rsqrt(epsilon = {e}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn reduce_shaped(&mut self, op: &str, x: &str, axes: &[i32], out_shape: &[usize]) -> String {
        let ca = self.emit_const_ints(axes);
        let ck = self.emit_const_bool(true);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = {op}(axes = {ca}, keep_dims = {ck}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn reshape_shaped(&mut self, x: &str, out_shape: &[usize]) -> String {
        let dims_i32: Vec<i32> = out_shape.iter().map(|&d| d as i32).collect();
        let cs = self.emit_const_ints(&dims_i32);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = reshape(shape = {cs}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn transpose_shaped(&mut self, x: &str, perm: &[i32], out_shape: &[usize]) -> String {
        let cp = self.emit_const_ints(perm);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = transpose(perm = {cp}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn matmul_shaped(
        &mut self,
        x: &str,
        y: &str,
        tx: bool,
        ty: bool,
        out_shape: &[usize],
    ) -> String {
        let ctx = self.emit_const_bool(tx);
        let cty = self.emit_const_bool(ty);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = matmul(transpose_x = {ctx}, transpose_y = {cty}, x = {x}, y = {y})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn concat_shaped(&mut self, vals: &[&str], axis: i32, out_shape: &[usize]) -> String {
        let ca = self.emit_const_int(axis);
        let ci = self.emit_const_bool(false);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let tuple = vals.join(", ");
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = concat(axis = {ca}, interleave = {ci}, values = ({tuple}))[name = string(\"{out}\")];"
        );
        out
    }

    pub fn slice_by_index(
        &mut self,
        x: &str,
        begin: &[i32],
        end: &[i32],
        out_shape: &[usize],
    ) -> String {
        let cb = self.emit_const_ints(begin);
        let ce = self.emit_const_ints(end);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = slice_by_index(begin = {cb}, end = {ce}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn softmax_shaped(&mut self, x: &str, axis: i32, out_shape: &[usize]) -> String {
        let ca = self.emit_const_int(axis);
        let out = self.fresh_var();
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {out} = softmax(axis = {ca}, x = {x})[name = string(\"{out}\")];"
        );
        out
    }

    pub fn identity_named(&mut self, x: &str, name: &str, out_shape: &[usize]) -> String {
        let sh = fmt_shape(out_shape);
        let _ = writeln!(
            self.body,
            "        tensor<fp16, {sh}> {name} = identity(x = {x})[name = string(\"{name}\")];"
        );
        name.to_string()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SurfaceLayout {
    pub batches: usize,
    pub batch_stride: usize,
    pub plane_stride: usize,
    pub row_stride: usize,
}

impl SurfaceLayout {
    fn default_for(c: usize, seq: usize) -> Self {
        let row_stride = align_up(seq * 2, 64);
        let plane_stride = row_stride;
        let batch_stride = c * plane_stride;
        Self {
            batches: 1,
            batch_stride,
            plane_stride,
            row_stride,
        }
    }
}

struct StagingDirGuard {
    path: Option<PathBuf>,
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}

pub struct RawAneModel {
    model: Retained<AnyObject>,
    request: Retained<AnyObject>,
    options: Retained<NSDictionary<NSString, AnyObject>>,
    input_surface: IOSurfaceRef,
    output_surface: IOSurfaceRef,
    input_alloc_bytes: usize,
    output_alloc_bytes: usize,
    pub input_layout: SurfaceLayout,
    pub output_layout: SurfaceLayout,
    in_channels: usize,
    out_channels: usize,
    seq: usize,
    loaded: bool,
    _staging_guard: Arc<StagingDirGuard>,
}

impl AneEvaluable for RawAneModel {
    #[inline]
    fn eval_ane(&self) -> Result<()> {
        self.eval()
    }
}

// SAFETY: Each RawAneModel owns independent ObjC model, request, and IOSurface
// handles; dual-die execution pins separate RawAneModel instances onto separate threads.
unsafe impl Send for RawAneModel {}
unsafe impl Sync for RawAneModel {}

impl Drop for RawAneModel {
    fn drop(&mut self) {
        if self.loaded {
            autoreleasepool(|_| unsafe {
                let mut err: *mut AnyObject = std::ptr::null_mut();
                let _: Bool = msg_send![&*self.model, unloadWithQoS: QOS_BACKGROUND_OR_DEFAULT, error: &mut err];
            });
            self.loaded = false;
        }
        unsafe {
            if !self.input_surface.is_null() {
                CFRelease(self.input_surface);
            }
            if !self.output_surface.is_null() {
                CFRelease(self.output_surface);
            }
        }
    }
}

unsafe fn nsdata_from_slice(bytes: &[u8]) -> Result<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSData").ok_or_else(|| CoremlError::Runtime("missing NSData".into()))?;
    let ptr = bytes.as_ptr() as *const c_void;
    let obj: Option<Retained<AnyObject>> =
        unsafe { msg_send![cls, dataWithBytes: ptr, length: bytes.len()] };
    obj.ok_or_else(|| CoremlError::Runtime("NSData dataWithBytes:length: returned nil".into()))
}

unsafe fn build_options(ane_instance: i32) -> Retained<NSDictionary<NSString, AnyObject>> {
    if ane_instance <= 0 {
        return NSDictionary::new();
    }
    let k1 = NSString::from_str("kANEFProcedureVariantHint");
    let v1: Retained<AnyObject> = unsafe { Retained::cast_unchecked(NSNumber::new_i32(1)) };
    let k2 = NSString::from_str("kANEFAneInstanceHint");
    let v2: Retained<AnyObject> =
        unsafe { Retained::cast_unchecked(NSNumber::new_i32(ane_instance)) };
    NSDictionary::from_slices(&[&*k1, &*k2], &[&*v1, &*v2])
}

unsafe fn parse_surface_layout(
    model: &AnyObject,
    c: usize,
    seq: usize,
) -> (SurfaceLayout, SurfaceLayout) {
    let mut in_l = SurfaceLayout::default_for(c, seq);
    let mut out_l = SurfaceLayout::default_for(c, seq);
    let inner: *mut AnyObject = unsafe { msg_send![model, model] };
    let target: &AnyObject = if !inner.is_null() {
        unsafe { &*inner }
    } else {
        model
    };
    let attrs: *mut AnyObject = unsafe { msg_send![target, modelAttributes] };
    if attrs.is_null() {
        return (in_l, out_l);
    }
    let attrs_dict: &NSDictionary<NSString, AnyObject> = unsafe { &*(attrs as *const NSDictionary<NSString, AnyObject>) };
    let key_net = NSString::from_str("NetworkStatusList");
    let Some(net_obj) = attrs_dict.objectForKey(&key_net) else {
        return (in_l, out_l);
    };
    let nets: &NSArray<AnyObject> = unsafe { &*(Retained::as_ptr(&net_obj) as *const NSArray<AnyObject>) };
    if nets.count() == 0 {
        return (in_l, out_l);
    }
    let first_net = nets.objectAtIndex(0);
    let net_dict: &NSDictionary<NSString, AnyObject> =
        unsafe { &*(Retained::as_ptr(&first_net) as *const NSDictionary<NSString, AnyObject>) };

    let parse_list = |list_key: &str, dst: &mut SurfaceLayout| {
        let k = NSString::from_str(list_key);
        let Some(list_obj) = net_dict.objectForKey(&k) else {
            return;
        };
        let arr: &NSArray<AnyObject> =
            unsafe { &*(Retained::as_ptr(&list_obj) as *const NSArray<AnyObject>) };
        if arr.count() == 0 {
            return;
        }
        let first = arr.objectAtIndex(0);
        let d: &NSDictionary<NSString, AnyObject> =
            unsafe { &*(Retained::as_ptr(&first) as *const NSDictionary<NSString, AnyObject>) };
        let read_usize = |name: &str, fallback: usize| -> usize {
            let kn = NSString::from_str(name);
            let Some(v) = d.objectForKey(&kn) else {
                return fallback;
            };
            let n: isize = unsafe { msg_send![&*v, integerValue] };
            n.max(1) as usize
        };
        dst.batches = read_usize("Batches", dst.batches);
        dst.batch_stride = read_usize("BatchStride", dst.batch_stride);
        dst.plane_stride = read_usize("PlaneStride", dst.plane_stride);
        dst.row_stride = read_usize("RowStride", dst.row_stride);
    };
    parse_list("LiveInputList", &mut in_l);
    parse_list("LiveOutputList", &mut out_l);
    (in_l, out_l)
}

unsafe fn make_byte_surface(bytes: usize) -> Result<(IOSurfaceRef, usize)> {
    let aligned = align_up(bytes.max(64), 16384);
    let keys: [&NSString; 6] = unsafe {
        [
            &*(kIOSurfaceWidth as *const NSString),
            &*(kIOSurfaceHeight as *const NSString),
            &*(kIOSurfaceBytesPerElement as *const NSString),
            &*(kIOSurfaceBytesPerRow as *const NSString),
            &*(kIOSurfaceAllocSize as *const NSString),
            &*(kIOSurfacePixelFormat as *const NSString),
        ]
    };
    let n_w: Retained<AnyObject> = unsafe { Retained::cast_unchecked(NSNumber::new_usize(aligned)) };
    let n_1: Retained<AnyObject> = unsafe { Retained::cast_unchecked(NSNumber::new_usize(1)) };
    let n_0: Retained<AnyObject> = unsafe { Retained::cast_unchecked(NSNumber::new_usize(0)) };
    let vals: [&AnyObject; 6] = [&*n_w, &*n_1, &*n_1, &*n_w, &*n_w, &*n_0];
    let dict = NSDictionary::from_slices(&keys, &vals);
    let surf = unsafe { IOSurfaceCreate(Retained::as_ptr(&dict) as *const c_void) };
    if surf.is_null() {
        return Err(CoremlError::Runtime(format!(
            "IOSurfaceCreate failed for {aligned} bytes"
        )));
    }
    // Fault the initial CPU VM mapping so `IOSurfaceGetBaseAddress` is immediately
    // valid and 16 KiB-page-aligned for UMA zero-copy Metal sharing.
    unsafe {
        IOSurfaceLock(surf, 0, std::ptr::null_mut());
        let base = IOSurfaceGetBaseAddress(surf);
        IOSurfaceUnlock(surf, 0, std::ptr::null_mut());
        if base.is_null() {
            CFRelease(surf);
            return Err(CoremlError::Runtime(format!(
                "IOSurfaceGetBaseAddress returned null for {aligned} bytes"
            )));
        }
    }
    Ok((surf, aligned))
}

unsafe fn query_surface_base_ptr(surface: IOSurfaceRef) -> Result<*mut u8> {
    if surface.is_null() {
        return Err(CoremlError::Runtime("null IOSurfaceRef".into()));
    }
    let ptr = unsafe {
        IOSurfaceLock(surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
        let base = IOSurfaceGetBaseAddress(surface) as *mut u8;
        IOSurfaceUnlock(surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
        base
    };
    if ptr.is_null() {
        return Err(CoremlError::Runtime("IOSurfaceGetBaseAddress returned null".into()));
    }
    Ok(ptr)
}

unsafe fn make_request(in_surf: IOSurfaceRef, out_surf: IOSurfaceRef) -> Result<Retained<AnyObject>> {
    let surf_cls = AnyClass::get(c"_ANEIOSurfaceObject")
        .ok_or_else(|| CoremlError::Runtime("missing _ANEIOSurfaceObject".into()))?;
    let req_cls = AnyClass::get(c"_ANERequest")
        .ok_or_else(|| CoremlError::Runtime("missing _ANERequest".into()))?;
    let in_obj: Option<Retained<AnyObject>> =
        unsafe { msg_send![surf_cls, objectWithIOSurface: in_surf] };
    let out_obj: Option<Retained<AnyObject>> =
        unsafe { msg_send![surf_cls, objectWithIOSurface: out_surf] };
    let (Some(in_obj), Some(out_obj)) = (in_obj, out_obj) else {
        return Err(CoremlError::Runtime("_ANEIOSurfaceObject creation failed".into()));
    };
    let ins = NSArray::from_slice(&[&*in_obj]);
    let outs = NSArray::from_slice(&[&*out_obj]);
    let zero: Retained<AnyObject> = unsafe { Retained::cast_unchecked(NSNumber::new_i32(0)) };
    let zero_num = NSNumber::new_i32(0);
    let idxs = NSArray::from_slice(&[&*zero]);
    let nil_ptr: *const AnyObject = std::ptr::null();
    let req: Option<Retained<AnyObject>> = unsafe {
        msg_send![
            req_cls,
            requestWithInputs: &*ins,
            inputIndices: &*idxs,
            outputs: &*outs,
            outputIndices: &*idxs,
            weightsBuffer: nil_ptr,
            perfStats: nil_ptr,
            procedureIndex: &*zero_num
        ]
    };
    req.ok_or_else(|| CoremlError::Runtime("_ANERequest creation returned nil".into()))
}

impl RawAneModel {
    pub fn compile_on_die(
        mil_text: &str,
        weight_bytes: &[u8],
        in_channels: usize,
        out_channels: usize,
        seq: usize,
        hint: AneInstanceHint,
    ) -> Result<Self> {
        Self::compile_single(mil_text, weight_bytes, in_channels, out_channels, seq, hint.as_raw())
    }

    pub fn compile_single(
        mil_text: &str,
        weight_bytes: &[u8],
        in_channels: usize,
        out_channels: usize,
        seq: usize,
        ane_instance: i32,
    ) -> Result<Self> {
        ensure_ane_framework()?;
        autoreleasepool(|_| unsafe {
            let (desc, hex_dir) = Self::prepare_descriptor_and_stage(mil_text, weight_bytes)?;
            let guard = Arc::new(StagingDirGuard {
                path: Some(hex_dir),
            });
            Self::build_from_descriptor(&desc, in_channels, out_channels, seq, ane_instance, true, guard)
        })
    }

    pub fn compile_pair(
        mil_text: &str,
        weight_bytes: &[u8],
        in_channels: usize,
        out_channels: usize,
        seq: usize,
    ) -> Result<(Self, Self)> {
        ensure_ane_framework()?;
        autoreleasepool(|_| unsafe {
            let (desc, hex_dir) = Self::prepare_descriptor_and_stage(mil_text, weight_bytes)?;
            let guard = Arc::new(StagingDirGuard {
                path: Some(hex_dir),
            });
            let m0 = Self::build_from_descriptor(
                &desc,
                in_channels,
                out_channels,
                seq,
                1,
                true,
                Arc::clone(&guard),
            )?;
            let m1 = Self::build_from_descriptor(
                &desc,
                in_channels,
                out_channels,
                seq,
                2,
                false,
                guard,
            )?;
            Ok((m0, m1))
        })
    }

    unsafe fn prepare_descriptor_and_stage(
        mil_text: &str,
        weight_bytes: &[u8],
    ) -> Result<(Retained<AnyObject>, PathBuf)> {
        let mil_data = unsafe { nsdata_from_slice(mil_text.as_bytes()) }?;
        let wt_data = unsafe { nsdata_from_slice(weight_bytes) }?;

        // macOS 27.2 requires {"data": NSData} without an NSNumber "offset" entry.
        let data_key = NSString::from_str("data");
        let inner_dict: Retained<NSDictionary<NSString, AnyObject>> =
            NSDictionary::from_slices(&[&*data_key], &[&*wt_data]);
        let inner_obj: Retained<AnyObject> = unsafe { Retained::cast_unchecked(inner_dict) };
        let path_key = NSString::from_str("@model_path/weights/weight.bin");
        let weights_dict: Retained<NSDictionary<NSString, AnyObject>> =
            NSDictionary::from_slices(&[&*path_key], &[&*inner_obj]);

        let desc_cls = AnyClass::get(c"_ANEInMemoryModelDescriptor")
            .ok_or_else(|| CoremlError::Runtime("missing _ANEInMemoryModelDescriptor".into()))?;
        let nil_dict: *const AnyObject = std::ptr::null();
        let desc: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                desc_cls,
                modelWithMILText: &*mil_data,
                weights: &*weights_dict,
                optionsPlist: nil_dict
            ]
        };
        let desc = desc.ok_or_else(|| CoremlError::Runtime("descriptor rejected".into()))?;

        let model_cls = AnyClass::get(c"_ANEInMemoryModel")
            .ok_or_else(|| CoremlError::Runtime("missing _ANEInMemoryModel".into()))?;
        let probe: Option<Retained<AnyObject>> =
            unsafe { msg_send![model_cls, inMemoryModelWithDescriptor: &*desc] };
        let probe = probe.ok_or_else(|| CoremlError::Runtime("inMemoryModel probe rejected".into()))?;
        let hex_ns: Retained<NSString> = unsafe { msg_send![&*probe, hexStringIdentifier] };
        let tmp_ns: *mut NSString = unsafe { NSTemporaryDirectory() };
        let tmp_str = if !tmp_ns.is_null() {
            unsafe { &*tmp_ns }.to_string()
        } else {
            std::env::temp_dir().to_string_lossy().into_owned()
        };
        let stage_dir = PathBuf::from(tmp_str).join(hex_ns.to_string());
        let weights_dir = stage_dir.join("weights");
        std::fs::create_dir_all(&weights_dir)?;
        std::fs::write(stage_dir.join("model.mil"), mil_text.as_bytes())?;
        std::fs::write(weights_dir.join("weight.bin"), weight_bytes)?;
        Ok((desc, stage_dir))
    }

    unsafe fn build_from_descriptor(
        desc: &AnyObject,
        in_channels: usize,
        out_channels: usize,
        seq: usize,
        ane_instance: i32,
        do_compile: bool,
        staging_guard: Arc<StagingDirGuard>,
    ) -> Result<Self> {
        let model_cls = AnyClass::get(c"_ANEInMemoryModel")
            .ok_or_else(|| CoremlError::Runtime("missing _ANEInMemoryModel".into()))?;
        let model: Option<Retained<AnyObject>> =
            unsafe { msg_send![model_cls, inMemoryModelWithDescriptor: desc] };
        let model = model.ok_or_else(|| CoremlError::Runtime("_ANEInMemoryModel rejected".into()))?;
        let options = unsafe { build_options(ane_instance) };

        if do_compile {
            let empty_opts: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ok: Bool = unsafe {
                msg_send![
                    &*model,
                    compileWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                    options: &*empty_opts,
                    error: &mut err
                ]
            };
            if !ok.as_bool() {
                return Err(CoremlError::Runtime(format!(
                    "ANE private compile failed (instance={ane_instance}): {}",
                    ns_error_msg(err)
                )));
            }
        }

        let mut load_err: *mut AnyObject = std::ptr::null_mut();
        let lok: Bool = unsafe {
            msg_send![
                &*model,
                loadWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                options: &*options,
                error: &mut load_err
            ]
        };
        if !lok.as_bool() {
            return Err(CoremlError::Runtime(format!(
                "ANE private load failed (instance={ane_instance}): {}",
                ns_error_msg(load_err)
            )));
        }

        let (mut input_layout, mut output_layout) =
            unsafe { parse_surface_layout(&model, in_channels, seq) };
        let min_in = in_channels * align_up(seq * 2, 64);
        let min_out = out_channels * align_up(seq * 2, 64);
        if input_layout.batch_stride < min_in {
            input_layout = SurfaceLayout::default_for(in_channels, seq);
        }
        if output_layout.batch_stride < min_out {
            output_layout = SurfaceLayout::default_for(out_channels, seq);
        }

        let in_bytes = (input_layout.batches * input_layout.batch_stride).max(min_in);
        let out_bytes = (output_layout.batches * output_layout.batch_stride).max(min_out);
        let (input_surface, input_alloc_bytes) = unsafe { make_byte_surface(in_bytes) }?;
        let (output_surface, output_alloc_bytes) = match unsafe { make_byte_surface(out_bytes) } {
            Ok(s) => s,
            Err(e) => {
                unsafe { CFRelease(input_surface) };
                return Err(e);
            }
        };
        let request = match unsafe { make_request(input_surface, output_surface) } {
            Ok(r) => r,
            Err(e) => {
                unsafe {
                    CFRelease(input_surface);
                    CFRelease(output_surface);
                }
                return Err(e);
            }
        };

        Ok(Self {
            model,
            request,
            options,
            input_surface,
            output_surface,
            input_alloc_bytes,
            output_alloc_bytes,
            input_layout,
            output_layout,
            in_channels,
            out_channels,
            seq,
            loaded: true,
            _staging_guard: staging_guard,
        })
    }

    /// Return the 16 KiB-page-aligned CPU virtual base pointer and allocation byte length
    /// of the input (`SurfaceSlot::Input(0)`) or output (`SurfaceSlot::Output(0)`) `IOSurface`.
    ///
    /// Suitable for UMA zero-copy buffer wrapping via `MTLDevice::newBufferWithBytesNoCopy`.
    /// The returned pointer remains valid for the lifetime of `&self`; callers must not mutate
    /// the backing memory concurrently with [`Self::eval`].
    pub fn iosurface_base_ptr_and_len(&self, slot: SurfaceSlot) -> Result<(*mut u8, usize)> {
        let (surf, alloc_bytes) = match slot {
            SurfaceSlot::Input(0) => (self.input_surface, self.input_alloc_bytes),
            SurfaceSlot::Output(0) => (self.output_surface, self.output_alloc_bytes),
            other => {
                return Err(CoremlError::Runtime(format!(
                    "RawAneModel has only slot 0 for Input/Output, got {other:?}"
                )));
            }
        };
        let ptr = unsafe { query_surface_base_ptr(surf) }?;
        Ok((ptr, alloc_bytes))
    }

    pub fn iosurface_raw_handle(&self, slot: SurfaceSlot) -> Result<*mut c_void> {
        match slot {
            SurfaceSlot::Input(0) => Ok(self.input_surface),
            SurfaceSlot::Output(0) => Ok(self.output_surface),
            other => Err(CoremlError::Runtime(format!(
                "RawAneModel has only slot 0 for Input/Output, got {other:?}"
            ))),
        }
    }

    pub fn write_input_f16(&mut self, data: &[f32]) {
        assert!(data.len() >= self.in_channels * self.seq);
        unsafe {
            IOSurfaceLock(self.input_surface, 0, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(self.input_surface) as *mut u8;
            let p_stride = self.input_layout.plane_stride;
            for c in 0..self.in_channels {
                let row_ptr = base.add(c * p_stride) as *mut u16;
                let dst_row = std::slice::from_raw_parts_mut(row_ptr, self.seq);
                let src_base = c * self.seq;
                f32_to_f16_slice(&data[src_base..src_base + self.seq], dst_row);
            }
            IOSurfaceUnlock(self.input_surface, 0, std::ptr::null_mut());
        }
    }

    pub fn read_output_f16(&self, dst: &mut [f32]) {
        assert!(dst.len() >= self.out_channels * self.seq);
        unsafe {
            IOSurfaceLock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
            let base = IOSurfaceGetBaseAddress(self.output_surface) as *const u8;
            let p_stride = self.output_layout.plane_stride;
            for c in 0..self.out_channels {
                let row_ptr = base.add(c * p_stride) as *const u16;
                let src_row = std::slice::from_raw_parts(row_ptr, self.seq);
                let dst_base = c * self.seq;
                f16_to_f32_slice(src_row, &mut dst[dst_base..dst_base + self.seq]);
            }
            IOSurfaceUnlock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
        }
    }

    /// Accumulate (`dst[i] += out[i]`) all `out_channels * seq` FP16 outputs into `dst`
    /// without allocating a full-size intermediate buffer.
    pub fn read_output_f16_accumulate(&self, dst: &mut [f32]) {
        assert!(dst.len() >= self.out_channels * self.seq);
        let mut row_tmp = vec![0.0f32; self.seq];
        unsafe {
            IOSurfaceLock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
            let base = IOSurfaceGetBaseAddress(self.output_surface) as *const u8;
            let p_stride = self.output_layout.plane_stride;
            for c in 0..self.out_channels {
                let row_ptr = base.add(c * p_stride) as *const u16;
                let src_row = std::slice::from_raw_parts(row_ptr, self.seq);
                f16_to_f32_slice(src_row, &mut row_tmp);
                let dst_base = c * self.seq;
                for (d, &v) in dst[dst_base..dst_base + self.seq]
                    .iter_mut()
                    .zip(row_tmp.iter())
                {
                    *d += v;
                }
            }
            IOSurfaceUnlock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
        }
    }

    pub fn eval(&self) -> Result<()> {
        autoreleasepool(|_| unsafe {
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ok: Bool = msg_send![
                &*self.model,
                evaluateWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                options: &*self.options,
                request: &*self.request,
                error: &mut err
            ];
            if !ok.as_bool() {
                return Err(CoremlError::Runtime(format!(
                    "ANE evaluate failed: {}",
                    ns_error_msg(err)
                )));
            }
            Ok(())
        })
    }

    pub fn read_output_f16_first(&self) -> f32 {
        unsafe {
            IOSurfaceLock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
            let base = IOSurfaceGetBaseAddress(self.output_surface) as *const u16;
            let val = f16::from_bits(*base).to_f32();
            IOSurfaceUnlock(
                self.output_surface,
                K_IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
            val
        }
    }

    pub fn io_dims(&self) -> (usize, usize, usize) {
        (self.in_channels, self.out_channels, self.seq)
    }
}

/// DFlash2 5-layer dense MIL program (1x1 convs). `width_div=2` yields a TP=2 shard.
pub fn build_dflash2_mil(
    seq: usize,
    n_layers: usize,
    int8: bool,
    width_div: usize,
    seed_base: u32,
) -> (String, Vec<u8>, usize, usize, usize) {
    let h = 2048usize;
    let tap_h = 10240usize;
    let qkv_h = 3584usize / width_div;
    let o_in = 2560usize / width_div;
    let inter = 6144usize / width_div;
    let mut g = MilProgramBuilder::new("taps", [1, tap_h, 1, seq], 16 * 1024 * 1024);
    let mut params = 0usize;

    let w_fc = g.emit_weight_1x1(h, tap_h, int8, seed_base);
    params += h * tap_h;
    let mut x = g.conv1x1("taps", &w_fc, h, seq);

    for li in 0..n_layers {
        let s = seed_base + ((li as u32 + 1) * 16);
        let w_qkv = g.emit_weight_1x1(qkv_h, h, int8, s + 1);
        params += qkv_h * h;
        let qkv = g.conv1x1(&x, &w_qkv, qkv_h, seq);
        let q_only = g.slice_channels(&qkv, 0, o_in, seq);
        let w_o = g.emit_weight_1x1(h, o_in, int8, s + 2);
        params += h * o_in;
        let attn_out = g.conv1x1(&q_only, &w_o, h, seq);
        let h_mid = g.binary("add", &x, &attn_out, h, seq);

        let w_gate = g.emit_weight_1x1(inter, h, int8, s + 3);
        let w_up = g.emit_weight_1x1(inter, h, int8, s + 4);
        let w_down = g.emit_weight_1x1(h, inter, int8, s + 5);
        params += 3 * inter * h;

        let gate = g.conv1x1(&h_mid, &w_gate, inter, seq);
        let up = g.conv1x1(&h_mid, &w_up, inter, seq);
        let gate_act = g.silu(&gate, inter, seq);
        let swiglu = g.binary("mul", &gate_act, &up, inter, seq);
        let ffn_out = g.conv1x1(&swiglu, &w_down, h, seq);
        x = g.binary("add", &h_mid, &ffn_out, h, seq);
    }

    let (mil, blob) = g.finish(&x);
    (mil, blob, tap_h, h, params)
}

/// Qwen4-35B-A3B shared expert (`h=2048`, `inter=512/width_div`) for `n_layers`.
pub fn build_shared_expert_mil(
    seq: usize,
    n_layers: usize,
    int8: bool,
    width_div: usize,
    seed_base: u32,
) -> (String, Vec<u8>, usize, usize, usize) {
    let h = 2048usize;
    let inter = 512usize / width_div;
    let mut g = MilProgramBuilder::new("x_in", [1, h, 1, seq], 128 * 1024 * 1024);
    let mut x = "x_in".to_string();
    let mut params = 0usize;

    for li in 0..n_layers {
        let s = seed_base + ((li as u32 + 1) * 8);
        let w_gate = g.emit_weight_1x1(inter, h, int8, s + 1);
        let w_up = g.emit_weight_1x1(inter, h, int8, s + 2);
        let w_down = g.emit_weight_1x1(h, inter, int8, s + 3);
        params += 3 * inter * h;

        let gate = g.conv1x1(&x, &w_gate, inter, seq);
        let up = g.conv1x1(&x, &w_up, inter, seq);
        let gate_act = g.silu(&gate, inter, seq);
        let swiglu = g.binary("mul", &gate_act, &up, inter, seq);
        let out = g.conv1x1(&swiglu, &w_down, h, seq);
        x = g.binary("add", &x, &out, h, seq);
    }

    let (mil, blob) = g.finish(&x);
    (mil, blob, h, h, params)
}

/// Qwen4 `m=512` prefill dense projection bank (`2048 -> 8192/width_div -> 2048`).
pub fn build_prefill_dense_mil(
    seq: usize,
    n_blocks: usize,
    int8: bool,
    width_div: usize,
    seed_base: u32,
) -> (String, Vec<u8>, usize, usize, usize) {
    let h = 2048usize;
    let up_h = 8192usize / width_div;
    let mut g = MilProgramBuilder::new("x_in", [1, h, 1, seq], 160 * 1024 * 1024);
    let mut x = "x_in".to_string();
    let mut params = 0usize;

    for bi in 0..n_blocks {
        let s = seed_base + ((bi as u32 + 1) * 8);
        let w_up = g.emit_weight_1x1(up_h, h, int8, s + 1);
        let w_down = g.emit_weight_1x1(h, up_h, int8, s + 2);
        params += 2 * up_h * h;

        let h1 = g.conv1x1(&x, &w_up, up_h, seq);
        let y = g.conv1x1(&h1, &w_down, h, seq);
        x = g.binary("add", &x, &y, h, seq);
    }

    let (mil, blob) = g.finish(&x);
    (mil, blob, h, h, params)
}

pub fn check_cstring_available() -> bool {
    let _ = CStr::from_bytes_with_nul(b"ok\0");
    ensure_ane_framework().is_ok()
}

#[derive(Debug, Clone)]
pub struct MultiSurfaceInfo {
    pub name: String,
    pub dims4: [usize; 4],
    pub layout: SurfaceLayout,
    pub alloc_bytes: usize,
    surface: IOSurfaceRef,
}

impl MultiSurfaceInfo {
    pub fn elem_count(&self) -> usize {
        self.dims4.iter().product()
    }

    /// Return the 16 KiB-page-aligned CPU virtual base pointer and allocation byte length
    /// for UMA zero-copy Metal sharing (`MTLDevice::newBufferWithBytesNoCopy`).
    pub fn base_ptr_and_len(&self) -> Result<(*mut u8, usize)> {
        let ptr = unsafe { query_surface_base_ptr(self.surface) }?;
        Ok((ptr, self.alloc_bytes))
    }

    /// Return a complete [`RawAneSurfaceView`] describing the backing `IOSurface`.
    pub fn surface_view(&self) -> Result<RawAneSurfaceView> {
        let (base_ptr, alloc_bytes) = self.base_ptr_and_len()?;
        Ok(RawAneSurfaceView {
            base_ptr,
            alloc_bytes,
            dims4: self.dims4,
            layout: self.layout,
        })
    }

    pub fn raw_handle(&self) -> *mut c_void {
        self.surface
    }
}

/// Zero-conversion FP16-to-FP16 row copy between two `IOSurface`s across all planes.
///
/// Copies `row_count` rows along axis 2 starting at `src_row_start` in `src` into `dst`
/// starting at `dst_row_start` (wrapping modularly modulo `dst.dims4[2]` when `wrap_dst` is true).
/// Used to commit only the `r = accepted + 1` newly produced KV rows (`~20 KiB`, `<5 µs`)
/// directly from `k_new`/`v_new` into `kc`/`vc` without CPU `f16 <-> f32` round-trips.
pub fn copy_surface_slice(
    src: &MultiSurfaceInfo,
    src_row_start: usize,
    dst: &mut MultiSurfaceInfo,
    dst_row_start: usize,
    row_count: usize,
    wrap_dst: bool,
) -> Result<()> {
    if src.dims4[1] != dst.dims4[1] {
        return Err(CoremlError::Runtime(format!(
            "copy_surface_slice plane mismatch: src '{}' has {} planes, dst '{}' has {}",
            src.name, src.dims4[1], dst.name, dst.dims4[1]
        )));
    }
    copy_surface_plane_slice(
        src,
        0,
        src_row_start,
        dst,
        0,
        dst_row_start,
        src.dims4[1],
        row_count,
        wrap_dst,
    )
}

/// Zero-conversion FP16-to-FP16 plane + row slice copy between two `IOSurface`s.
///
/// Supports scattering KV heads from a full `[nkv, r, hd]` `inject_ctx` output surface
/// into per-die TP=2 `[nkv/2, w, hd]` `kc`/`vc` input surfaces (`src_plane_start = die * nkv/2`,
/// `dst_plane_start = 0`, `plane_count = nkv/2`) with optional modular ring wrap on `dst`.
pub fn copy_surface_plane_slice(
    src: &MultiSurfaceInfo,
    src_plane_start: usize,
    src_row_start: usize,
    dst: &mut MultiSurfaceInfo,
    dst_plane_start: usize,
    dst_row_start: usize,
    plane_count: usize,
    row_count: usize,
    wrap_dst: bool,
) -> Result<()> {
    if row_count == 0 || plane_count == 0 {
        return Ok(());
    }
    if src.dims4[0] != dst.dims4[0] || src.dims4[3] != dst.dims4[3] {
        return Err(CoremlError::Runtime(format!(
            "copy_surface_plane_slice incompatible dims: src {:?} vs dst {:?}",
            src.dims4, dst.dims4
        )));
    }
    if src_plane_start + plane_count > src.dims4[1]
        || dst_plane_start + plane_count > dst.dims4[1]
    {
        return Err(CoremlError::Runtime(format!(
            "copy_surface_plane_slice plane range out of bounds: src={}..{} (max {}), dst={}..{} (max {})",
            src_plane_start,
            src_plane_start + plane_count,
            src.dims4[1],
            dst_plane_start,
            dst_plane_start + plane_count,
            dst.dims4[1]
        )));
    }
    if src_row_start + row_count > src.dims4[2] {
        return Err(CoremlError::Runtime(format!(
            "copy_surface_plane_slice src rows {}..{} exceed {}",
            src_row_start,
            src_row_start + row_count,
            src.dims4[2]
        )));
    }
    let dst_rows_cap = dst.dims4[2];
    if dst_rows_cap == 0 {
        return Err(CoremlError::Runtime("dst surface has 0 rows".into()));
    }
    if wrap_dst {
        if row_count > dst_rows_cap {
            return Err(CoremlError::Runtime(format!(
                "copy_surface_plane_slice row_count {row_count} exceeds ring capacity {dst_rows_cap}"
            )));
        }
    } else if dst_row_start + row_count > dst_rows_cap {
        return Err(CoremlError::Runtime(format!(
            "copy_surface_plane_slice dst rows {}..{} exceed {}",
            dst_row_start,
            dst_row_start + row_count,
            dst_rows_cap
        )));
    }

    let row_bytes = src.dims4[3] * 2;
    let batches = src.dims4[0];
    let dst_start_mod = if wrap_dst {
        dst_row_start % dst_rows_cap
    } else {
        dst_row_start
    };
    let first_rows = row_count.min(dst_rows_cap - dst_start_mod);
    let second_rows = row_count - first_rows;
    let packed_contiguous =
        src.layout.row_stride == row_bytes && dst.layout.row_stride == row_bytes;
    let same_surface = src.surface == dst.surface;

    unsafe {
        if same_surface {
            IOSurfaceLock(dst.surface, 0, std::ptr::null_mut());
        } else {
            IOSurfaceLock(src.surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
            IOSurfaceLock(dst.surface, 0, std::ptr::null_mut());
        }
        let src_base = IOSurfaceGetBaseAddress(src.surface) as *const u8;
        let dst_base = IOSurfaceGetBaseAddress(dst.surface) as *mut u8;

        for b in 0..batches {
            for p in 0..plane_count {
                let s_plane = b * src.layout.batch_stride
                    + (src_plane_start + p) * src.layout.plane_stride;
                let d_plane = b * dst.layout.batch_stride
                    + (dst_plane_start + p) * dst.layout.plane_stride;

                if packed_contiguous {
                    let s_ptr1 = src_base.add(s_plane + src_row_start * src.layout.row_stride);
                    let d_ptr1 = dst_base.add(d_plane + dst_start_mod * dst.layout.row_stride);
                    if same_surface {
                        std::ptr::copy(s_ptr1, d_ptr1, first_rows * row_bytes);
                    } else {
                        std::ptr::copy_nonoverlapping(s_ptr1, d_ptr1, first_rows * row_bytes);
                    }
                    if second_rows > 0 {
                        let s_ptr2 = src_base
                            .add(s_plane + (src_row_start + first_rows) * src.layout.row_stride);
                        let d_ptr2 = dst_base.add(d_plane);
                        if same_surface {
                            std::ptr::copy(s_ptr2, d_ptr2, second_rows * row_bytes);
                        } else {
                            std::ptr::copy_nonoverlapping(s_ptr2, d_ptr2, second_rows * row_bytes);
                        }
                    }
                } else {
                    for r in 0..row_count {
                        let s_row = src_row_start + r;
                        let d_row = if r < first_rows {
                            dst_start_mod + r
                        } else {
                            r - first_rows
                        };
                        let s_ptr = src_base.add(s_plane + s_row * src.layout.row_stride);
                        let d_ptr = dst_base.add(d_plane + d_row * dst.layout.row_stride);
                        if same_surface {
                            std::ptr::copy(s_ptr, d_ptr, row_bytes);
                        } else {
                            std::ptr::copy_nonoverlapping(s_ptr, d_ptr, row_bytes);
                        }
                    }
                }
            }
        }

        if same_surface {
            IOSurfaceUnlock(dst.surface, 0, std::ptr::null_mut());
        } else {
            IOSurfaceUnlock(dst.surface, 0, std::ptr::null_mut());
            IOSurfaceUnlock(src.surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
        }
    }
    Ok(())
}

pub struct RawAneMultiModel {
    model: Retained<AnyObject>,
    request: Retained<AnyObject>,
    options: Retained<NSDictionary<NSString, AnyObject>>,
    pub inputs: Vec<MultiSurfaceInfo>,
    pub outputs: Vec<MultiSurfaceInfo>,
    loaded: bool,
    _staging_guard: Arc<StagingDirGuard>,
}

impl AneEvaluable for RawAneMultiModel {
    #[inline]
    fn eval_ane(&self) -> Result<()> {
        self.eval()
    }
}

unsafe impl Send for RawAneMultiModel {}
unsafe impl Sync for RawAneMultiModel {}

impl Drop for RawAneMultiModel {
    fn drop(&mut self) {
        if self.loaded {
            autoreleasepool(|_| unsafe {
                let mut err: *mut AnyObject = std::ptr::null_mut();
                let _: Bool = msg_send![&*self.model, unloadWithQoS: QOS_BACKGROUND_OR_DEFAULT, error: &mut err];
            });
            self.loaded = false;
        }
        unsafe {
            for s in &self.inputs {
                if !s.surface.is_null() {
                    CFRelease(s.surface);
                }
            }
            for s in &self.outputs {
                if !s.surface.is_null() {
                    CFRelease(s.surface);
                }
            }
        }
    }
}

fn shape_to_4d(shape: &[usize]) -> [usize; 4] {
    assert!(!shape.is_empty() && shape.len() <= 4);
    let mut d = [1usize; 4];
    let off = 4 - shape.len();
    for (i, &v) in shape.iter().enumerate() {
        d[off + i] = v;
    }
    d
}

fn default_layout_4d(dims4: [usize; 4]) -> SurfaceLayout {
    let row_stride = align_up(dims4[3] * 2, 64);
    let plane_stride = dims4[2] * row_stride;
    let batch_stride = dims4[1] * plane_stride;
    SurfaceLayout {
        batches: dims4[0],
        batch_stride,
        plane_stride,
        row_stride,
    }
}

unsafe fn query_multi_io_specs(
    model: &AnyObject,
    specs: &[(&str, &[usize])],
    is_output: bool,
) -> Result<(Vec<(String, [usize; 4], SurfaceLayout)>, Vec<Retained<AnyObject>>)> {
    let inner: *mut AnyObject = unsafe { msg_send![model, model] };
    let target: &AnyObject = if !inner.is_null() {
        unsafe { &*inner }
    } else {
        model
    };

    let attrs: *mut AnyObject = unsafe { msg_send![target, modelAttributes] };
    let attrs_dict: Option<&NSDictionary<NSString, AnyObject>> = if attrs.is_null() {
        None
    } else {
        Some(unsafe { &*(attrs as *const NSDictionary<NSString, AnyObject>) })
    };

    let can_proc_info: Bool = unsafe {
        msg_send![target, respondsToSelector: sel!(procedureInfoForProcedureIndex:)]
    };
    let proc_info_obj: Option<Retained<AnyObject>> = if can_proc_info.as_bool() {
        let p: *mut AnyObject =
            unsafe { msg_send![target, procedureInfoForProcedureIndex: 0u32] };
        unsafe { Retained::retain(p) }
    } else {
        None
    };

    let idx_key = NSString::from_str(if is_output {
        "ANEFModelOutputSymbolIndexArray"
    } else {
        "ANEFModelInputSymbolIndexArray"
    });
    let sym_indices_obj: Option<Retained<AnyObject>> = proc_info_obj.as_ref().and_then(|p| {
        let pd: &NSDictionary<NSString, AnyObject> =
            unsafe { &*(Retained::as_ptr(p) as *const NSDictionary<NSString, AnyObject>) };
        pd.objectForKey(&idx_key)
    });

    let mut retained_idx_objs: Vec<Retained<AnyObject>> = Vec::with_capacity(specs.len());
    let mut symbol_indices: Vec<usize> = Vec::with_capacity(specs.len());
    let use_proc_indices = sym_indices_obj.as_ref().is_some_and(|obj| {
        let arr: &NSArray<AnyObject> =
            unsafe { &*(Retained::as_ptr(obj) as *const NSArray<AnyObject>) };
        arr.count() == specs.len()
    });
    if use_proc_indices {
        let obj = sym_indices_obj.as_ref().expect("checked");
        let arr: &NSArray<AnyObject> =
            unsafe { &*(Retained::as_ptr(obj) as *const NSArray<AnyObject>) };
        for i in 0..specs.len() {
            let item = arr.objectAtIndex(i);
            let idx_val: isize = unsafe { msg_send![&*item, integerValue] };
            symbol_indices.push(idx_val.max(0) as usize);
            retained_idx_objs.push(item);
        }
    } else {
        for i in 0..specs.len() {
            symbol_indices.push(i);
            retained_idx_objs.push(unsafe { Retained::cast_unchecked(NSNumber::new_usize(i)) });
        }
    }

    let sym_key = NSString::from_str(if is_output {
        "kANEFModelOutputSymbolsArrayKey"
    } else {
        "kANEFModelInputSymbolsArrayKey"
    });
    let desc_key = NSString::from_str("ANEFModelDescription");
    let symbols_obj = attrs_dict
        .and_then(|d| d.objectForKey(&desc_key))
        .and_then(|desc| {
            let dd: &NSDictionary<NSString, AnyObject> =
                unsafe { &*(Retained::as_ptr(&desc) as *const NSDictionary<NSString, AnyObject>) };
            dd.objectForKey(&sym_key)
        });

    let net_key = NSString::from_str("NetworkStatusList");
    let list_key = NSString::from_str(if is_output {
        "LiveOutputList"
    } else {
        "LiveInputList"
    });
    let live_obj = attrs_dict
        .and_then(|d| d.objectForKey(&net_key))
        .and_then(|nets_obj| {
            let nets: &NSArray<AnyObject> = unsafe {
                &*(Retained::as_ptr(&nets_obj) as *const NSArray<AnyObject>)
            };
            if nets.count() > 0 {
                let first = nets.objectAtIndex(0);
                let nd: &NSDictionary<NSString, AnyObject> = unsafe {
                    &*(Retained::as_ptr(&first) as *const NSDictionary<NSString, AnyObject>)
                };
                nd.objectForKey(&list_key)
            } else {
                None
            }
        });

    let mut out = Vec::with_capacity(specs.len());
    for (slot, &sym_idx) in symbol_indices.iter().enumerate() {
        let full_sym: String = if let Some(ref so) = symbols_obj {
            let arr: &NSArray<AnyObject> =
                unsafe { &*(Retained::as_ptr(so) as *const NSArray<AnyObject>) };
            if sym_idx < arr.count() {
                let s_obj = arr.objectAtIndex(sym_idx);
                let s_ns: &NSString =
                    unsafe { &*(Retained::as_ptr(&s_obj) as *const NSString) };
                s_ns.to_string()
            } else {
                specs[slot].0.to_string()
            }
        } else {
            specs[slot].0.to_string()
        };
        let bare = full_sym
            .split('@')
            .next()
            .unwrap_or(specs[slot].0)
            .to_string();

        let (_, shape) = specs
            .iter()
            .find(|(nm, _)| *nm == bare)
            .copied()
            .ok_or_else(|| {
                CoremlError::Runtime(format!(
                    "ANE symbol '{}' (bare '{}') not in expected specs",
                    full_sym, bare
                ))
            })?;
        let dims4 = shape_to_4d(shape);
        let mut layout = default_layout_4d(dims4);

        if let Some(ref lo) = live_obj {
            let arr: &NSArray<AnyObject> =
                unsafe { &*(Retained::as_ptr(lo) as *const NSArray<AnyObject>) };
            let ks = NSString::from_str("Symbol");
            let kn = NSString::from_str("Name");
            for li in 0..arr.count() {
                let item = arr.objectAtIndex(li);
                let d: &NSDictionary<NSString, AnyObject> = unsafe {
                    &*(Retained::as_ptr(&item) as *const NSDictionary<NSString, AnyObject>)
                };
                let matches = [&ks, &kn].iter().any(|k| {
                    d.objectForKey(k)
                        .map(|v| {
                            let s: &NSString =
                                unsafe { &*(Retained::as_ptr(&v) as *const NSString) };
                            let sv = s.to_string();
                            sv == full_sym || sv == bare || sv.split('@').next() == Some(bare.as_str())
                        })
                        .unwrap_or(false)
                });
                if matches {
                    let read_u = |name: &str, fb: usize| -> usize {
                        let key = NSString::from_str(name);
                        let Some(v) = d.objectForKey(&key) else {
                            return fb;
                        };
                        let n: isize = unsafe { msg_send![&*v, integerValue] };
                        n.max(1) as usize
                    };
                    let batches = read_u("Batches", dims4[0]);
                    let row_stride = read_u("RowStride", layout.row_stride);
                    let plane_stride = read_u("PlaneStride", layout.plane_stride);
                    let batch_stride = read_u("BatchStride", layout.batch_stride);
                    let row_ok = dims4[2] == 1 || row_stride >= dims4[3] * 2;
                    let plane_ok = plane_stride >= dims4[2].max(1) * row_stride.max(dims4[3] * 2);
                    let batch_ok = batch_stride >= dims4[1] * plane_stride;
                    if row_ok && plane_ok && batch_ok {
                        layout = SurfaceLayout {
                            batches: batches.max(dims4[0]),
                            batch_stride,
                            plane_stride,
                            row_stride,
                        };
                    }
                    break;
                }
            }
        }
        out.push((bare, dims4, layout));
    }

    Ok((out, retained_idx_objs))
}

impl RawAneMultiModel {
    pub fn compile_on_die(
        mil_text: &str,
        weight_bytes: &[u8],
        inputs: &[(&str, &[usize])],
        outputs: &[(&str, &[usize])],
        hint: AneInstanceHint,
    ) -> Result<Self> {
        Self::compile_single(mil_text, weight_bytes, inputs, outputs, hint.as_raw())
    }

    pub fn compile_single(
        mil_text: &str,
        weight_bytes: &[u8],
        inputs: &[(&str, &[usize])],
        outputs: &[(&str, &[usize])],
        ane_instance: i32,
    ) -> Result<Self> {
        ensure_ane_framework()?;
        autoreleasepool(|_| unsafe {
            let (desc, hex_dir) = RawAneModel::prepare_descriptor_and_stage(mil_text, weight_bytes)?;
            let guard = Arc::new(StagingDirGuard {
                path: Some(hex_dir),
            });
            Self::build_multi_from_descriptor(&desc, inputs, outputs, ane_instance, true, guard)
        })
    }

    pub fn compile_pair(
        mil_text: &str,
        weight_bytes: &[u8],
        inputs: &[(&str, &[usize])],
        outputs: &[(&str, &[usize])],
    ) -> Result<(Self, Self)> {
        ensure_ane_framework()?;
        autoreleasepool(|_| unsafe {
            let (desc, hex_dir) = RawAneModel::prepare_descriptor_and_stage(mil_text, weight_bytes)?;
            let guard = Arc::new(StagingDirGuard {
                path: Some(hex_dir),
            });
            let m0 = Self::build_multi_from_descriptor(
                &desc,
                inputs,
                outputs,
                1,
                true,
                Arc::clone(&guard),
            )?;
            let m1 =
                Self::build_multi_from_descriptor(&desc, inputs, outputs, 2, false, guard)?;
            Ok((m0, m1))
        })
    }

    unsafe fn build_multi_from_descriptor(
        desc: &AnyObject,
        input_specs: &[(&str, &[usize])],
        output_specs: &[(&str, &[usize])],
        ane_instance: i32,
        do_compile: bool,
        staging_guard: Arc<StagingDirGuard>,
    ) -> Result<Self> {
        let model_cls = AnyClass::get(c"_ANEInMemoryModel")
            .ok_or_else(|| CoremlError::Runtime("missing _ANEInMemoryModel".into()))?;
        let model: Option<Retained<AnyObject>> =
            unsafe { msg_send![model_cls, inMemoryModelWithDescriptor: desc] };
        let model = model.ok_or_else(|| CoremlError::Runtime("_ANEInMemoryModel rejected".into()))?;
        let options = unsafe { build_options(ane_instance) };

        if do_compile {
            let empty_opts: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ok: Bool = unsafe {
                msg_send![
                    &*model,
                    compileWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                    options: &*empty_opts,
                    error: &mut err
                ]
            };
            if !ok.as_bool() {
                return Err(CoremlError::Runtime(format!(
                    "ANE private multi compile failed (instance={ane_instance}): {}",
                    ns_error_msg(err)
                )));
            }
        }

        let mut load_err: *mut AnyObject = std::ptr::null_mut();
        let lok: Bool = unsafe {
            msg_send![
                &*model,
                loadWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                options: &*options,
                error: &mut load_err
            ]
        };
        if !lok.as_bool() {
            return Err(CoremlError::Runtime(format!(
                "ANE private multi load failed (instance={ane_instance}): {}",
                ns_error_msg(load_err)
            )));
        }

        let (in_meta, in_idx_objs) = unsafe { query_multi_io_specs(&model, input_specs, false) }?;
        let (out_meta, out_idx_objs) = unsafe { query_multi_io_specs(&model, output_specs, true) }?;

        let surf_cls = AnyClass::get(c"_ANEIOSurfaceObject")
            .ok_or_else(|| CoremlError::Runtime("missing _ANEIOSurfaceObject".into()))?;
        let req_cls = AnyClass::get(c"_ANERequest")
            .ok_or_else(|| CoremlError::Runtime("missing _ANERequest".into()))?;

        let mut inputs = Vec::with_capacity(in_meta.len());
        let mut in_surf_objs = Vec::with_capacity(in_meta.len());
        for (name, dims4, layout) in in_meta {
            let bytes = layout.batches * layout.batch_stride;
            let (surface, alloc_bytes) = unsafe { make_byte_surface(bytes) }?;
            let obj: Option<Retained<AnyObject>> =
                unsafe { msg_send![surf_cls, objectWithIOSurface: surface] };
            let obj = match obj {
                Some(o) => o,
                None => {
                    unsafe { CFRelease(surface) };
                    return Err(CoremlError::Runtime("_ANEIOSurfaceObject failed".into()));
                }
            };
            in_surf_objs.push(obj);
            inputs.push(MultiSurfaceInfo {
                name,
                dims4,
                layout,
                alloc_bytes,
                surface,
            });
        }

        let mut outputs: Vec<MultiSurfaceInfo> = Vec::with_capacity(out_meta.len());
        let mut out_surf_objs = Vec::with_capacity(out_meta.len());
        for (name, dims4, layout) in out_meta {
            let bytes = layout.batches * layout.batch_stride;
            let (surface, alloc_bytes) = match unsafe { make_byte_surface(bytes) } {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        for s in &inputs {
                            CFRelease(s.surface);
                        }
                        for s in &outputs {
                            CFRelease(s.surface);
                        }
                    }
                    return Err(e);
                }
            };
            let obj: Option<Retained<AnyObject>> =
                unsafe { msg_send![surf_cls, objectWithIOSurface: surface] };
            let obj = match obj {
                Some(o) => o,
                None => {
                    unsafe {
                        CFRelease(surface);
                        for s in &inputs {
                            CFRelease(s.surface);
                        }
                        for s in &outputs {
                            CFRelease(s.surface);
                        }
                    }
                    return Err(CoremlError::Runtime("_ANEIOSurfaceObject failed".into()));
                }
            };
            out_surf_objs.push(obj);
            outputs.push(MultiSurfaceInfo {
                name,
                dims4,
                layout,
                alloc_bytes,
                surface,
            });
        }

        let in_refs: Vec<&AnyObject> = in_surf_objs.iter().map(|o| &**o).collect();
        let out_refs: Vec<&AnyObject> = out_surf_objs.iter().map(|o| &**o).collect();
        let in_idx_refs: Vec<&AnyObject> = in_idx_objs.iter().map(|o| &**o).collect();
        let out_idx_refs: Vec<&AnyObject> = out_idx_objs.iter().map(|o| &**o).collect();

        let ns_ins = NSArray::from_slice(&in_refs);
        let ns_outs = NSArray::from_slice(&out_refs);
        let ns_in_idxs = NSArray::from_slice(&in_idx_refs);
        let ns_out_idxs = NSArray::from_slice(&out_idx_refs);
        let zero_num = NSNumber::new_i32(0);
        let nil_ptr: *const AnyObject = std::ptr::null();

        let req: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                req_cls,
                requestWithInputs: &*ns_ins,
                inputIndices: &*ns_in_idxs,
                outputs: &*ns_outs,
                outputIndices: &*ns_out_idxs,
                weightsBuffer: nil_ptr,
                perfStats: nil_ptr,
                procedureIndex: &*zero_num
            ]
        };
        let Some(request) = req else {
            unsafe {
                for s in &inputs {
                    CFRelease(s.surface);
                }
                for s in &outputs {
                    CFRelease(s.surface);
                }
            }
            return Err(CoremlError::Runtime("_ANERequest multi creation returned nil".into()));
        };

        Ok(Self {
            model,
            request,
            options,
            inputs,
            outputs,
            loaded: true,
            _staging_guard: staging_guard,
        })
    }

    pub fn input_slot(&self, name: &str) -> Option<usize> {
        self.inputs.iter().position(|s| s.name == name)
    }

    pub fn output_slot(&self, name: &str) -> Option<usize> {
        self.outputs.iter().position(|s| s.name == name)
    }

    /// Return the 16 KiB-page-aligned CPU virtual base pointer and allocation byte length
    /// for an input or output `IOSurface`, ready for `MTLDevice::newBufferWithBytesNoCopy`.
    ///
    /// The returned pointer remains valid for the lifetime of `&self`; callers must
    /// synchronize CPU/Metal writes against [`Self::eval`].
    pub fn iosurface_base_ptr_and_len(&self, slot: SurfaceSlot) -> Result<(*mut u8, usize)> {
        self.surface_info(slot)?.base_ptr_and_len()
    }

    pub fn surface_view(&self, slot: SurfaceSlot) -> Result<RawAneSurfaceView> {
        self.surface_info(slot)?.surface_view()
    }

    pub fn surface_info(&self, slot: SurfaceSlot) -> Result<&MultiSurfaceInfo> {
        match slot {
            SurfaceSlot::Input(i) => self.inputs.get(i).ok_or_else(|| {
                CoremlError::Runtime(format!(
                    "ANE input slot {i} out of bounds (len={})",
                    self.inputs.len()
                ))
            }),
            SurfaceSlot::Output(i) => self.outputs.get(i).ok_or_else(|| {
                CoremlError::Runtime(format!(
                    "ANE output slot {i} out of bounds (len={})",
                    self.outputs.len()
                ))
            }),
        }
    }

    pub fn surface_info_mut(&mut self, slot: SurfaceSlot) -> Result<&mut MultiSurfaceInfo> {
        match slot {
            SurfaceSlot::Input(i) => {
                let len = self.inputs.len();
                self.inputs.get_mut(i).ok_or_else(|| {
                    CoremlError::Runtime(format!("ANE input slot {i} out of bounds (len={len})"))
                })
            }
            SurfaceSlot::Output(i) => {
                let len = self.outputs.len();
                self.outputs.get_mut(i).ok_or_else(|| {
                    CoremlError::Runtime(format!("ANE output slot {i} out of bounds (len={len})"))
                })
            }
        }
    }

    pub fn zero_all_inputs(&mut self) {
        for s in &self.inputs {
            unsafe {
                IOSurfaceLock(s.surface, 0, std::ptr::null_mut());
                let base = IOSurfaceGetBaseAddress(s.surface) as *mut u8;
                let total = s.layout.batches * s.layout.batch_stride;
                std::ptr::write_bytes(base, 0, total);
                IOSurfaceUnlock(s.surface, 0, std::ptr::null_mut());
            }
        }
    }

    pub fn zero_input_slot(&mut self, slot: usize) -> Result<()> {
        let info = self.surface_info(SurfaceSlot::Input(slot))?;
        unsafe {
            IOSurfaceLock(info.surface, 0, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(info.surface) as *mut u8;
            let total = info.layout.batches * info.layout.batch_stride;
            std::ptr::write_bytes(base, 0, total);
            IOSurfaceUnlock(info.surface, 0, std::ptr::null_mut());
        }
        Ok(())
    }

    /// Update only `row_count` rows (axis 2) of input `slot` in-place via SIMD `f32 -> f16`
    /// conversion, optionally wrapping modularly around `dims4[2]` (e.g. a rolling KV ring).
    ///
    /// `data` is laid out contiguously as `[d0, d1, row_count, d3]`.
    pub fn write_f16_slice(
        &mut self,
        slot: usize,
        row_start: usize,
        row_count: usize,
        wrap_ring: bool,
        data: &[f32],
    ) -> Result<()> {
        if row_count == 0 {
            return Ok(());
        }
        let info = self.surface_info(SurfaceSlot::Input(slot))?;
        let [d0, d1, d2, d3] = info.dims4;
        if d2 == 0 {
            return Err(CoremlError::Runtime(format!(
                "input '{}' has 0 rows",
                info.name
            )));
        }
        if wrap_ring {
            if row_count > d2 {
                return Err(CoremlError::Runtime(format!(
                    "input '{}' ring write row_count {row_count} > capacity {d2}",
                    info.name
                )));
            }
        } else if row_start + row_count > d2 {
            return Err(CoremlError::Runtime(format!(
                "input '{}' write rows {}..{} exceed {d2}",
                info.name,
                row_start,
                row_start + row_count
            )));
        }
        let need = d0 * d1 * row_count * d3;
        if data.len() < need {
            return Err(CoremlError::Runtime(format!(
                "input '{}' slice buffer len {} < required {need}",
                info.name,
                data.len()
            )));
        }
        let start_mod = if wrap_ring { row_start % d2 } else { row_start };
        let first_rows = row_count.min(d2 - start_mod);
        let surface = info.surface;
        let layout = info.layout;
        unsafe {
            IOSurfaceLock(surface, 0, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(surface) as *mut u8;
            let mut src_off = 0usize;
            for b in 0..d0 {
                for c in 0..d1 {
                    let plane_base = b * layout.batch_stride + c * layout.plane_stride;
                    for r in 0..row_count {
                        let dst_row = if r < first_rows {
                            start_mod + r
                        } else {
                            r - first_rows
                        };
                        let ptr = base.add(plane_base + dst_row * layout.row_stride) as *mut u16;
                        let dst_slice = std::slice::from_raw_parts_mut(ptr, d3);
                        f32_to_f16_slice(&data[src_off..src_off + d3], dst_slice);
                        src_off += d3;
                    }
                }
            }
            IOSurfaceUnlock(surface, 0, std::ptr::null_mut());
        }
        Ok(())
    }

    /// Update only `row_count` rows (axis 2) of input `slot` in-place from pre-encoded FP16 bits.
    ///
    /// `bits` is laid out contiguously as `[d0, d1, row_count, d3]`.
    pub fn write_f16_bits_slice(
        &mut self,
        slot: usize,
        row_start: usize,
        row_count: usize,
        wrap_ring: bool,
        bits: &[u16],
    ) -> Result<()> {
        if row_count == 0 {
            return Ok(());
        }
        let info = self.surface_info(SurfaceSlot::Input(slot))?;
        let [d0, d1, d2, d3] = info.dims4;
        if wrap_ring {
            if d2 == 0 || row_count > d2 {
                return Err(CoremlError::Runtime(format!(
                    "input '{}' ring write row_count {row_count} > capacity {d2}",
                    info.name
                )));
            }
        } else if row_start + row_count > d2 {
            return Err(CoremlError::Runtime(format!(
                "input '{}' write rows {}..{} exceed {d2}",
                info.name,
                row_start,
                row_start + row_count
            )));
        }
        let need = d0 * d1 * row_count * d3;
        if bits.len() < need {
            return Err(CoremlError::Runtime(format!(
                "input '{}' bits buffer len {} < required {need}",
                info.name,
                bits.len()
            )));
        }
        let start_mod = if wrap_ring { row_start % d2 } else { row_start };
        let first_rows = row_count.min(d2 - start_mod);
        let surface = info.surface;
        let layout = info.layout;
        unsafe {
            IOSurfaceLock(surface, 0, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(surface) as *mut u8;
            let mut src_off = 0usize;
            for b in 0..d0 {
                for c in 0..d1 {
                    let plane_base = b * layout.batch_stride + c * layout.plane_stride;
                    for r in 0..row_count {
                        let dst_row = if r < first_rows {
                            start_mod + r
                        } else {
                            r - first_rows
                        };
                        let ptr = base.add(plane_base + dst_row * layout.row_stride) as *mut u16;
                        std::ptr::copy_nonoverlapping(bits.as_ptr().add(src_off), ptr, d3);
                        src_off += d3;
                    }
                }
            }
            IOSurfaceUnlock(surface, 0, std::ptr::null_mut());
        }
        Ok(())
    }

    /// Copy `row_count` FP16 rows directly from an output slot of `self` into an input slot
    /// of `self` without CPU float conversion.
    pub fn copy_output_slice_to_input(
        &mut self,
        out_slot: usize,
        src_row_start: usize,
        in_slot: usize,
        dst_row_start: usize,
        row_count: usize,
        wrap_dst: bool,
    ) -> Result<()> {
        let src = self.outputs.get(out_slot).ok_or_else(|| {
            CoremlError::Runtime(format!("ANE output slot {out_slot} out of bounds"))
        })?;
        let dst = self.inputs.get_mut(in_slot).ok_or_else(|| {
            CoremlError::Runtime(format!("ANE input slot {in_slot} out of bounds"))
        })?;
        copy_surface_slice(src, src_row_start, dst, dst_row_start, row_count, wrap_dst)
    }

    /// Copy `row_count` FP16 rows directly from `src_model`'s `src_slot` into `self`'s
    /// `dst_in_slot` without CPU float conversion.
    pub fn copy_surface_slice_from(
        &mut self,
        src_model: &RawAneMultiModel,
        src_slot: SurfaceSlot,
        src_row_start: usize,
        dst_in_slot: usize,
        dst_row_start: usize,
        row_count: usize,
        wrap_dst: bool,
    ) -> Result<()> {
        let src = src_model.surface_info(src_slot)?;
        let dst = self.surface_info_mut(SurfaceSlot::Input(dst_in_slot))?;
        copy_surface_slice(src, src_row_start, dst, dst_row_start, row_count, wrap_dst)
    }

    pub fn write_input_f16_slot(&mut self, slot: usize, data: &[f32]) -> Result<()> {
        let info = self.surface_info(SurfaceSlot::Input(slot))?;
        let need = info.elem_count();
        if data.len() < need {
            return Err(CoremlError::Runtime(format!(
                "input '{}' buffer len {} < required {need}",
                info.name,
                data.len()
            )));
        }
        let [d0, d1, d2, d3] = info.dims4;
        let surface = info.surface;
        let layout = info.layout;
        unsafe {
            IOSurfaceLock(surface, 0, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(surface) as *mut u8;
            let mut src_off = 0usize;
            for b in 0..d0 {
                for c in 0..d1 {
                    for h in 0..d2 {
                        let ptr = base.add(
                            b * layout.batch_stride
                                + c * layout.plane_stride
                                + h * layout.row_stride,
                        ) as *mut u16;
                        let dst_row = std::slice::from_raw_parts_mut(ptr, d3);
                        f32_to_f16_slice(&data[src_off..src_off + d3], dst_row);
                        src_off += d3;
                    }
                }
            }
            IOSurfaceUnlock(surface, 0, std::ptr::null_mut());
        }
        Ok(())
    }

    pub fn write_input_f16(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let slot = self
            .input_slot(name)
            .ok_or_else(|| CoremlError::Runtime(format!("unknown ANE input surface '{name}'")))?;
        self.write_input_f16_slot(slot, data)
    }

    pub fn read_output_f16_slot(&self, slot: usize, dst: &mut [f32]) -> Result<()> {
        let info = self.surface_info(SurfaceSlot::Output(slot))?;
        let need = info.elem_count();
        if dst.len() < need {
            return Err(CoremlError::Runtime(format!(
                "output '{}' buffer len {} < required {need}",
                info.name,
                dst.len()
            )));
        }
        let [d0, d1, d2, d3] = info.dims4;
        let surface = info.surface;
        let layout = info.layout;
        unsafe {
            IOSurfaceLock(surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(surface) as *const u8;
            let mut dst_off = 0usize;
            for b in 0..d0 {
                for c in 0..d1 {
                    for h in 0..d2 {
                        let ptr = base.add(
                            b * layout.batch_stride
                                + c * layout.plane_stride
                                + h * layout.row_stride,
                        ) as *const u16;
                        let src_row = std::slice::from_raw_parts(ptr, d3);
                        f16_to_f32_slice(src_row, &mut dst[dst_off..dst_off + d3]);
                        dst_off += d3;
                    }
                }
            }
            IOSurfaceUnlock(surface, K_IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
        }
        Ok(())
    }

    pub fn read_output_f16(&self, name: &str, dst: &mut [f32]) -> Result<()> {
        let slot = self
            .output_slot(name)
            .ok_or_else(|| CoremlError::Runtime(format!("unknown ANE output surface '{name}'")))?;
        self.read_output_f16_slot(slot, dst)
    }

    pub fn eval(&self) -> Result<()> {
        autoreleasepool(|_| unsafe {
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ok: Bool = msg_send![
                &*self.model,
                evaluateWithQoS: QOS_BACKGROUND_OR_DEFAULT,
                options: &*self.options,
                request: &*self.request,
                error: &mut err
            ];
            if !ok.as_bool() {
                return Err(CoremlError::Runtime(format!(
                    "ANE evaluate failed: {}",
                    ns_error_msg(err)
                )));
            }
            Ok(())
        })
    }
}

/// How Die 1 and Die 2 outputs are combined in [`AnePrefillDenseCoRunner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillReduceMode {
    /// Column-parallel TP=2 (`SwiGLU` / `up->down` projections): `out = die1 + die2`.
    Sum,
    /// Row-parallel TP=2 (wide linear projection): `out = concat_channels(die1, die2)`.
    ConcatChannels,
}

/// Per-dispatch latency telemetry returned by [`AnePrefillHandle`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AnePrefillTiming {
    pub die1_ms: f64,
    pub die2_ms: f64,
    pub wall_ms: f64,
}

/// Owned output returned by [`AnePrefillHandle::wait`].
#[derive(Debug, Clone)]
pub struct AnePrefillOutput {
    /// Channel-major `[out_channels, seq]` FP32 result.
    pub data: Vec<f32>,
    pub timing: AnePrefillTiming,
}

struct DualPrefillModels {
    die1: RawAneModel,
    die2: RawAneModel,
}

/// Asynchronous handle for an in-flight Dual-ANE prefill dense projection.
///
/// While this handle is in flight, Metal GPU can execute attention or MoE routed
/// experts concurrently (`21.1 TFLOPS` Dual-ANE at ~0.0% GPU slowdown measured on M2 Ultra).
pub struct AnePrefillHandle {
    rx: mpsc::Receiver<Result<AnePrefillTiming>>,
    cached: Option<Result<AnePrefillTiming>>,
    models: Arc<Mutex<DualPrefillModels>>,
    out_channels: usize,
    die_out_channels: usize,
    seq: usize,
    reduce_mode: PrefillReduceMode,
}

impl AnePrefillHandle {
    /// Non-blocking check for whether the Dual-ANE dispatch has completed.
    pub fn is_ready(&mut self) -> bool {
        if self.cached.is_some() {
            return true;
        }
        match self.rx.try_recv() {
            Ok(res) => {
                self.cached = Some(res);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.cached = Some(Err(CoremlError::Runtime(
                    "ANE prefill worker channel disconnected".into(),
                )));
                true
            }
        }
    }

    fn take_timing(&mut self) -> Result<AnePrefillTiming> {
        if let Some(res) = self.cached.take() {
            return res;
        }
        self.rx.recv().map_err(|_| {
            CoremlError::Runtime("ANE prefill worker terminated before reply".into())
        })?
    }

    /// Block until both ANE dies finish, reduce outputs into caller-owned `dst`
    /// (`len >= out_channels * seq`, channel-major), and return timing telemetry.
    pub fn wait_into(mut self, dst: &mut [f32]) -> Result<AnePrefillTiming> {
        let need = self.out_channels * self.seq;
        if dst.len() < need {
            return Err(CoremlError::Runtime(format!(
                "AnePrefillHandle::wait_into buffer len {} < required {need}",
                dst.len()
            )));
        }
        let timing = self.take_timing()?;
        let guard = self
            .models
            .lock()
            .map_err(|_| CoremlError::Runtime("ANE prefill model mutex poisoned".into()))?;
        match self.reduce_mode {
            PrefillReduceMode::Sum => {
                guard.die1.read_output_f16(&mut dst[..need]);
                guard.die2.read_output_f16_accumulate(&mut dst[..need]);
            }
            PrefillReduceMode::ConcatChannels => {
                let half = self.die_out_channels * self.seq;
                guard.die1.read_output_f16(&mut dst[..half]);
                guard.die2.read_output_f16(&mut dst[half..half * 2]);
            }
        }
        Ok(timing)
    }

    /// Block until both ANE dies finish, returning timing only (for zero-copy callers
    /// that read output IOSurfaces directly on Metal).
    pub fn wait_zero_copy(mut self) -> Result<AnePrefillTiming> {
        self.take_timing()
    }

    /// Block until both ANE dies finish and return the reduced FP32 output buffer.
    pub fn wait(self) -> Result<AnePrefillOutput> {
        let mut data = vec![0.0f32; self.out_channels * self.seq];
        let timing = self.wait_into(&mut data)?;
        Ok(AnePrefillOutput { data, timing })
    }
}

/// Dual-ANE (`kANEFAneInstanceHint = 1, 2`) prefill dense/SwiGLU co-execution helper.
///
/// Offloads `m = 512` (or configurable `seq`) INT8/FP16 dense or shared-expert SwiGLU
/// projections to both M2 Ultra ANE dies concurrently with Metal GPU prefill
/// (`21.1 TFLOPS` @ `0.0%` measured GPU slowdown in `wave20_3`).
pub struct AnePrefillDenseCoRunner {
    models: Arc<Mutex<DualPrefillModels>>,
    in_channels: usize,
    out_channels: usize,
    die_out_channels: usize,
    seq: usize,
    reduce_mode: PrefillReduceMode,
    tx: Option<mpsc::Sender<mpsc::Sender<Result<AnePrefillTiming>>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for AnePrefillDenseCoRunner {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl AnePrefillDenseCoRunner {
    fn spawn_from_models(
        die1: RawAneModel,
        die2: RawAneModel,
        in_channels: usize,
        out_channels: usize,
        die_out_channels: usize,
        seq: usize,
        reduce_mode: PrefillReduceMode,
    ) -> Self {
        let models = Arc::new(Mutex::new(DualPrefillModels { die1, die2 }));
        let worker_models = Arc::clone(&models);
        let (tx, rx) = mpsc::channel::<mpsc::Sender<Result<AnePrefillTiming>>>();
        let worker = std::thread::Builder::new()
            .name("rlx-ane-prefill-co".into())
            .spawn(move || {
                while let Ok(reply) = rx.recv() {
                    let res = match worker_models.lock() {
                        Ok(guard) => {
                            let t0 = Instant::now();
                            eval_parallel_two_dies(&guard.die1, &guard.die2).map(
                                |(die1_ms, die2_ms)| AnePrefillTiming {
                                    die1_ms,
                                    die2_ms,
                                    wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                                },
                            )
                        }
                        Err(_) => Err(CoremlError::Runtime(
                            "ANE prefill worker mutex poisoned".into(),
                        )),
                    };
                    let _ = reply.send(res);
                }
            })
            .expect("spawn rlx-ane-prefill-co worker thread");
        Self {
            models,
            in_channels,
            out_channels,
            die_out_channels,
            seq,
            reduce_mode,
            tx: Some(tx),
            worker: Some(worker),
        }
    }

    /// Compile a Dual-ANE TP=2 SwiGLU shared-expert or dense FFN co-runner
    /// (`hidden -> inter -> hidden`, split `inter/2` per die) from BF16 weight bytes.
    ///
    /// - `gate_bf16`: `[inter, hidden]` row-major BF16
    /// - `up_bf16`: `[inter, hidden]` row-major BF16
    /// - `down_bf16`: `[hidden, inter]` row-major BF16
    pub fn compile_swiglu_bf16(
        hidden: usize,
        inter: usize,
        seq: usize,
        gate_bf16: &[u8],
        up_bf16: &[u8],
        down_bf16: &[u8],
        int8: bool,
    ) -> Result<Self> {
        if !inter.is_multiple_of(2) || inter == 0 {
            return Err(CoremlError::Runtime(format!(
                "AnePrefillDenseCoRunner::compile_swiglu_bf16 requires even non-zero inter, got {inter}"
            )));
        }
        let half_inter = inter / 2;
        let expect_in = inter * hidden * 2;
        let expect_down = hidden * inter * 2;
        if gate_bf16.len() != expect_in || up_bf16.len() != expect_in || down_bf16.len() != expect_down {
            return Err(CoremlError::Runtime(format!(
                "SwiGLU BF16 weight byte length mismatch for hidden={hidden} inter={inter}"
            )));
        }
        let row_bytes = hidden * 2;
        let build_die = |die: usize| -> (String, Vec<u8>) {
            let mut g = MilProgramBuilder::new("x_in", [1, hidden, 1, seq], 32 * 1024 * 1024);
            let r_lo = die * half_inter * row_bytes;
            let r_hi = (die + 1) * half_inter * row_bytes;
            let w_gate =
                g.emit_weight_1x1_from_bf16(half_inter, hidden, &gate_bf16[r_lo..r_hi], int8);
            let w_up = g.emit_weight_1x1_from_bf16(half_inter, hidden, &up_bf16[r_lo..r_hi], int8);
            let w_down = g.emit_weight_1x1_from_bf16_col_slice(
                hidden,
                inter,
                die * half_inter,
                half_inter,
                down_bf16,
                int8,
            );
            let gate = g.conv1x1("x_in", &w_gate, half_inter, seq);
            let up = g.conv1x1("x_in", &w_up, half_inter, seq);
            let gate_act = g.silu(&gate, half_inter, seq);
            let swi = g.binary("mul", &gate_act, &up, half_inter, seq);
            let out = g.conv1x1(&swi, &w_down, hidden, seq);
            g.finish(&out)
        };
        let (mil1, blob1) = build_die(0);
        let (mil2, blob2) = build_die(1);
        let (die1, die2) = if mil1 == mil2 && blob1 == blob2 {
            RawAneModel::compile_pair(&mil1, &blob1, hidden, hidden, seq)?
        } else {
            let d1 = RawAneModel::compile_on_die(
                &mil1,
                &blob1,
                hidden,
                hidden,
                seq,
                AneInstanceHint::Die1,
            )?;
            let d2 = RawAneModel::compile_on_die(
                &mil2,
                &blob2,
                hidden,
                hidden,
                seq,
                AneInstanceHint::Die2,
            )?;
            (d1, d2)
        };
        Ok(Self::spawn_from_models(
            die1,
            die2,
            hidden,
            hidden,
            hidden,
            seq,
            PrefillReduceMode::Sum,
        ))
    }

    /// Compile a Dual-ANE TP=2 wide linear projection (`in_dim -> out_dim`, split
    /// `out_dim / 2` rows per die) from BF16 `[out_dim, in_dim]` weight bytes.
    pub fn compile_linear_bf16(
        in_dim: usize,
        out_dim: usize,
        seq: usize,
        weight_bf16: &[u8],
        int8: bool,
    ) -> Result<Self> {
        if !out_dim.is_multiple_of(2) || out_dim == 0 {
            return Err(CoremlError::Runtime(format!(
                "AnePrefillDenseCoRunner::compile_linear_bf16 requires even non-zero out_dim, got {out_dim}"
            )));
        }
        let half_out = out_dim / 2;
        if weight_bf16.len() != out_dim * in_dim * 2 {
            return Err(CoremlError::Runtime(format!(
                "linear BF16 weight len {} != expected {}",
                weight_bf16.len(),
                out_dim * in_dim * 2
            )));
        }
        let half_bytes = half_out * in_dim * 2;
        let build_die = |slice: &[u8]| -> (String, Vec<u8>) {
            let mut g = MilProgramBuilder::new("x_in", [1, in_dim, 1, seq], 16 * 1024 * 1024);
            let w = g.emit_weight_1x1_from_bf16(half_out, in_dim, slice, int8);
            let out = g.conv1x1("x_in", &w, half_out, seq);
            g.finish(&out)
        };
        let (mil1, blob1) = build_die(&weight_bf16[..half_bytes]);
        let (mil2, blob2) = build_die(&weight_bf16[half_bytes..]);
        let (die1, die2) = if mil1 == mil2 && blob1 == blob2 {
            RawAneModel::compile_pair(&mil1, &blob1, in_dim, half_out, seq)?
        } else {
            let d1 = RawAneModel::compile_on_die(
                &mil1,
                &blob1,
                in_dim,
                half_out,
                seq,
                AneInstanceHint::Die1,
            )?;
            let d2 = RawAneModel::compile_on_die(
                &mil2,
                &blob2,
                in_dim,
                half_out,
                seq,
                AneInstanceHint::Die2,
            )?;
            (d1, d2)
        };
        Ok(Self::spawn_from_models(
            die1,
            die2,
            in_dim,
            out_dim,
            half_out,
            seq,
            PrefillReduceMode::ConcatChannels,
        ))
    }

    /// Compile the `wave20_3` benchmark dense projection bank (`m = 512`, INT8, 2 dies,
    /// `2048 -> 4096/die -> 2048 × n_blocks`) for standalone or concurrent Metal prefill validation.
    pub fn compile_synthetic_prefill_bank(
        seq: usize,
        n_blocks: usize,
        int8: bool,
        seed_base: u32,
    ) -> Result<Self> {
        let (mil, blob, in_c, out_c, _params) =
            build_prefill_dense_mil(seq, n_blocks, int8, 2, seed_base);
        let (die1, die2) = RawAneModel::compile_pair(&mil, &blob, in_c, out_c, seq)?;
        Ok(Self::spawn_from_models(
            die1,
            die2,
            in_c,
            out_c,
            out_c,
            seq,
            PrefillReduceMode::Sum,
        ))
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (self.in_channels, self.out_channels, self.seq)
    }

    pub fn reduce_mode(&self) -> PrefillReduceMode {
        self.reduce_mode
    }

    /// Expose 16 KiB-aligned input IOSurface `(ptr, alloc_bytes)` for both dies so Metal
    /// can populate `x` directly via `MTLDevice::newBufferWithBytesNoCopy`.
    pub fn input_surface_ptrs(&self) -> Result<((*mut u8, usize), (*mut u8, usize))> {
        let guard = self
            .models
            .lock()
            .map_err(|_| CoremlError::Runtime("ANE prefill model mutex poisoned".into()))?;
        let p1 = guard.die1.iosurface_base_ptr_and_len(SurfaceSlot::Input(0))?;
        let p2 = guard.die2.iosurface_base_ptr_and_len(SurfaceSlot::Input(0))?;
        Ok((p1, p2))
    }

    /// Expose 16 KiB-aligned output IOSurface `(ptr, alloc_bytes)` for both dies.
    pub fn output_surface_ptrs(&self) -> Result<((*mut u8, usize), (*mut u8, usize))> {
        let guard = self
            .models
            .lock()
            .map_err(|_| CoremlError::Runtime("ANE prefill model mutex poisoned".into()))?;
        let p1 = guard.die1.iosurface_base_ptr_and_len(SurfaceSlot::Output(0))?;
        let p2 = guard.die2.iosurface_base_ptr_and_len(SurfaceSlot::Output(0))?;
        Ok((p1, p2))
    }

    /// Write channel-major `[in_channels, seq]` FP32 input into both dies' IOSurfaces
    /// (SIMD `f32 -> f16`) and dispatch Dual-ANE execution asynchronously.
    pub fn submit_async(&self, x_channel_major: &[f32]) -> Result<AnePrefillHandle> {
        let need = self.in_channels * self.seq;
        if x_channel_major.len() < need {
            return Err(CoremlError::Runtime(format!(
                "AnePrefillDenseCoRunner::submit_async len {} < required {need}",
                x_channel_major.len()
            )));
        }
        {
            let mut guard = self
                .models
                .lock()
                .map_err(|_| CoremlError::Runtime("ANE prefill model mutex poisoned".into()))?;
            guard.die1.write_input_f16(&x_channel_major[..need]);
            guard.die2.write_input_f16(&x_channel_major[..need]);
        }
        self.submit_zero_copy_async()
    }

    /// Dispatch Dual-ANE execution asynchronously assuming both input IOSurfaces have
    /// already been populated via UMA zero-copy (`input_surface_ptrs()`).
    pub fn submit_zero_copy_async(&self) -> Result<AnePrefillHandle> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| CoremlError::Runtime("ANE prefill worker shut down".into()))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(reply_tx)
            .map_err(|_| CoremlError::Runtime("ANE prefill worker disconnected".into()))?;
        Ok(AnePrefillHandle {
            rx: reply_rx,
            cached: None,
            models: Arc::clone(&self.models),
            out_channels: self.out_channels,
            die_out_channels: self.die_out_channels,
            seq: self.seq,
            reduce_mode: self.reduce_mode,
        })
    }
}
