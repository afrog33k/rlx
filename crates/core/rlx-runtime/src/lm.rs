// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic language-model runner trait and shared builder.
//!
//! Until now every `rlx-<family>` model crate carried its own
//! `*RunnerBuilder` (Qwen3RunnerBuilder, Llama32RunnerBuilder, …)
//! with the same fields, the same `*ConfigSource { Embedded |
//! JsonFile | Explicit(T) }` enum, and the same auto-packed-GGUF
//! heuristic. This module hoists those shapes upstream so that:
//!
//!   1. `LmRunner` can live in `rlx-runtime` (today's home in
//!      `rlx-cli` forces every model crate to take a dependency on
//!      the CLI helper crate).
//!   2. Per-family runners can `Deref` to / wrap [`LmRunnerBuilder`]
//!      instead of redefining the same fields.
//!   3. Downstream tools (`skill`, web apps) can talk to runners
//!      through one trait without compiling in every model crate.
//!
//! The trait surface mirrors the existing `rlx_cli::LmRunner`. The
//! CLI re-export is kept for backwards compat.

use std::path::{Path, PathBuf};

use crate::Device;

/// Opaque auxiliary session state carried alongside [`SessionSnapshot::kv`]
/// for hybrid/SSM/speculative runners (e.g. Qwen4 GatedDeltaNet `conv` +
/// `scan`, PLE `conv` + n-gram token history, MTP residual, DFlash2 context
/// ring/KV). Pure-attention runners leave `extra` as `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionExtraState {
    pub tensors: Vec<(String, Vec<f32>)>,
    pub u32_vecs: Vec<(String, Vec<u32>)>,
    pub scalars: Vec<(String, u64)>,
    pub last_logits: Option<Vec<f32>>,
}

impl SessionExtraState {
    /// Approximate heap payload size in bytes.
    pub fn byte_len(&self) -> usize {
        let f_bytes: usize = self
            .tensors
            .iter()
            .map(|(_, v)| v.len() * std::mem::size_of::<f32>())
            .sum();
        let u_bytes: usize = self
            .u32_vecs
            .iter()
            .map(|(_, v)| v.len() * std::mem::size_of::<u32>())
            .sum();
        let l_bytes = self
            .last_logits
            .as_ref()
            .map_or(0, |v| v.len() * std::mem::size_of::<f32>());
        f_bytes + u_bytes + self.scalars.len() * std::mem::size_of::<u64>() + l_bytes
    }

    /// Move all `f32` buffers into `pool` (cleared while preserving capacity)
    /// so subsequent exports can reuse already-faulted pages.
    pub fn recycle_into(self, pool: &mut Vec<Vec<f32>>) {
        for (_, mut v) in self.tensors {
            if v.capacity() > 0 {
                v.clear();
                pool.push(v);
            }
        }
        if let Some(mut v) = self.last_logits
            && v.capacity() > 0
        {
            v.clear();
            pool.push(v);
        }
    }
}

/// A model-agnostic decode-session snapshot: the KV cache plus the token
/// history that produced it (and optional recurrent/speculative state).
/// Used by the prompt cache and session parker to reuse a prefix or restore
/// a displaced conversation.
#[derive(Debug, Clone)]
pub struct SessionSnapshot {
    pub kv: crate::kv_cache::LayerKvCache,
    pub tokens: Vec<u32>,
    pub extra: Option<SessionExtraState>,
}

/// Float precision / compression encoding for `RLXQ4SN1` session snapshot wire framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnapshotWireFormat {
    /// Raw uncompressed little-endian `f32` slices (default; lossless).
    #[default]
    F32,
    /// RNE-rounded `bfloat16` payload (`2x` smaller than `f32`).
    Bf16,
    /// Symmetric per-block 8-bit quantization (`Q8_BLOCK = 64` + `f32` scale, `~3.76x` smaller).
    Q8,
    /// Hybrid encoding: `Q8` for KV / DFlash caches, `Bf16` for GDN/PLE recurrent states.
    Hybrid,
}

impl SnapshotWireFormat {
    /// Parse a wire format name (`"f32"`, `"bf16"`, `"q8"`, `"hybrid"`, or empty for `"f32"`).
    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "hybrid" | "bf16_q8" => Ok(Self::Hybrid),
            other => anyhow::bail!(
                "unsupported session snapshot wire format '{other}' (expected f32, bf16, q8, or hybrid)"
            ),
        }
    }

    #[inline]
    pub const fn flag_bits(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::Bf16 => SNAPSHOT_WIRE_FLAG_BF16,
            Self::Q8 => SNAPSHOT_WIRE_FLAG_Q8,
            Self::Hybrid => SNAPSHOT_WIRE_FLAG_HYBRID,
        }
    }

    #[inline]
    fn resolve_tensor_format(self, is_kv_or_dflash: bool) -> Self {
        match self {
            Self::Hybrid => {
                if is_kv_or_dflash {
                    Self::Q8
                } else {
                    Self::Bf16
                }
            }
            other => other,
        }
    }
}

/// Magic header for bulk-slice [`SessionSnapshot`] wire framing.
pub const SESSION_SNAPSHOT_WIRE_MAGIC: &[u8; 8] = b"RLXQ4SN1";
const SESSION_SNAPSHOT_WIRE_VERSION: u32 = 1;
const SNAPSHOT_WIRE_FLAG_HAS_EXTRA: u32 = 0x1;
const SNAPSHOT_WIRE_FLAG_BF16: u32 = 0x2;
const SNAPSHOT_WIRE_FLAG_Q8: u32 = 0x4;
const SNAPSHOT_WIRE_FLAG_HYBRID: u32 = 0x8;
const SNAPSHOT_WIRE_FLAGS_KNOWN: u32 = SNAPSHOT_WIRE_FLAG_HAS_EXTRA
    | SNAPSHOT_WIRE_FLAG_BF16
    | SNAPSHOT_WIRE_FLAG_Q8
    | SNAPSHOT_WIRE_FLAG_HYBRID;
pub const SESSION_SNAPSHOT_Q8_BLOCK: usize = 64;
const PARALLEL_WIRE_MIN_FLOATS: usize = 65_536;
const PARALLEL_WIRE_MAX_THREADS: usize = 8;

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[inline]
fn wire_floats_byte_len(elem_len: usize, fmt: SnapshotWireFormat) -> usize {
    match fmt {
        SnapshotWireFormat::F32 => elem_len * std::mem::size_of::<f32>(),
        SnapshotWireFormat::Bf16 => elem_len * std::mem::size_of::<u16>(),
        SnapshotWireFormat::Q8 => {
            if elem_len == 0 {
                0
            } else {
                elem_len.div_ceil(SESSION_SNAPSHOT_Q8_BLOCK) * std::mem::size_of::<f32>() + elem_len
            }
        }
        SnapshotWireFormat::Hybrid => unreachable!("Hybrid must resolve per-tensor before byte_len"),
    }
}

fn write_wire_floats_into(dst: &mut [u8], vals: &[f32], fmt: SnapshotWireFormat) {
    if vals.is_empty() {
        return;
    }
    match fmt {
        SnapshotWireFormat::F32 => {
            #[cfg(target_endian = "little")]
            {
                let bytes = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals))
                };
                dst.copy_from_slice(bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (&x, slot) in vals.iter().zip(dst.chunks_exact_mut(4)) {
                    slot.copy_from_slice(&x.to_le_bytes());
                }
            }
        }
        SnapshotWireFormat::Bf16 => {
            for (&x, slot) in vals.iter().zip(dst.chunks_exact_mut(2)) {
                slot.copy_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
            }
        }
        SnapshotWireFormat::Q8 => {
            let n_blocks = vals.len().div_ceil(SESSION_SNAPSHOT_Q8_BLOCK);
            let scales_bytes_len = n_blocks * std::mem::size_of::<f32>();
            let (scales_bytes, q_bytes) = dst.split_at_mut(scales_bytes_len);
            for (bi, (chunk, q_chunk)) in vals
                .chunks(SESSION_SNAPSHOT_Q8_BLOCK)
                .zip(q_bytes.chunks_mut(SESSION_SNAPSHOT_Q8_BLOCK))
                .enumerate()
            {
                let mut sum_check = 0.0f32;
                let mut max_abs = 0.0f32;
                for &x in chunk {
                    let ax = x.abs();
                    sum_check += ax;
                    max_abs = max_abs.max(ax);
                }
                if sum_check.is_finite() {
                    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                    scales_bytes[bi * 4..(bi + 1) * 4].copy_from_slice(&scale.to_le_bytes());
                    if scale > 0.0 {
                        let inv = 127.0 / max_abs;
                        for (&x, q_out) in chunk.iter().zip(q_chunk.iter_mut()) {
                            *q_out = ((x * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                        }
                    } else {
                        q_chunk.fill(0);
                    }
                } else {
                    let mut finite_max = 0.0f32;
                    for &x in chunk {
                        let ax = x.abs();
                        if ax.is_finite() && ax > finite_max {
                            finite_max = ax;
                        }
                    }
                    let scale = if finite_max > 0.0 { finite_max / 127.0 } else { 0.0 };
                    scales_bytes[bi * 4..(bi + 1) * 4].copy_from_slice(&scale.to_le_bytes());
                    if scale > 0.0 {
                        let inv = 127.0 / finite_max;
                        for (&x, q_out) in chunk.iter().zip(q_chunk.iter_mut()) {
                            let q = if x.is_finite() {
                                (x * inv).round().clamp(-127.0, 127.0) as i8
                            } else {
                                0i8
                            };
                            *q_out = q as u8;
                        }
                    } else {
                        q_chunk.fill(0);
                    }
                }
            }
        }
        SnapshotWireFormat::Hybrid => unreachable!("Hybrid must resolve per-tensor before write"),
    }
}

fn skip_wire_floats(
    bytes: &[u8],
    count: usize,
    fmt: SnapshotWireFormat,
) -> anyhow::Result<(&[u8], &[u8])> {
    if count == 0 {
        return Ok((&[], bytes));
    }
    let payload_len = match fmt {
        SnapshotWireFormat::F32 => count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 slice length overflow"))?,
        SnapshotWireFormat::Bf16 => count
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 BF16 slice length overflow"))?,
        SnapshotWireFormat::Q8 => {
            let n_blocks = count.div_ceil(SESSION_SNAPSHOT_Q8_BLOCK);
            let scales_bytes_len = n_blocks
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 Q8 scale overflow"))?;
            scales_bytes_len
                .checked_add(count)
                .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 Q8 payload overflow"))?
        }
        SnapshotWireFormat::Hybrid => unreachable!("Hybrid must resolve per-tensor before skip"),
    };
    if bytes.len() < payload_len {
        anyhow::bail!(
            "RLXQ4SN1 truncated payload: expected {payload_len} bytes, got {}",
            bytes.len()
        );
    }
    Ok(bytes.split_at(payload_len))
}

/// Decode a single encoded float wire payload (`F32`, `Bf16`, or `Q8`) directly
/// into `dst` without allocating an intermediate buffer.
pub fn decode_wire_floats_into_slice(
    head: &[u8],
    dst: &mut [f32],
    fmt: SnapshotWireFormat,
) {
    let count = dst.len();
    if count == 0 {
        return;
    }
    match fmt {
        SnapshotWireFormat::F32 => {
            assert_eq!(head.len(), count * std::mem::size_of::<f32>());
            #[cfg(target_endian = "little")]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    head.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    count * std::mem::size_of::<f32>(),
                );
            }
            #[cfg(not(target_endian = "little"))]
            {
                let decoded = rlx_ir::bytes::decode_le_vec::<f32>(head);
                dst.copy_from_slice(&decoded);
            }
        }
        SnapshotWireFormat::Bf16 => {
            assert_eq!(head.len(), count * std::mem::size_of::<u16>());
            for (d, raw) in dst.iter_mut().zip(head.chunks_exact(2)) {
                *d = bf16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
            }
        }
        SnapshotWireFormat::Q8 => {
            let n_blocks = count.div_ceil(SESSION_SNAPSHOT_Q8_BLOCK);
            let scales_bytes_len = n_blocks * std::mem::size_of::<f32>();
            assert_eq!(head.len(), scales_bytes_len + count);
            let (scales_raw, q_raw) = head.split_at(scales_bytes_len);
            for (bi, (dst_chunk, q_chunk)) in dst
                .chunks_mut(SESSION_SNAPSHOT_Q8_BLOCK)
                .zip(q_raw.chunks(SESSION_SNAPSHOT_Q8_BLOCK))
                .enumerate()
            {
                let s_off = bi * 4;
                let scale = f32::from_le_bytes([
                    scales_raw[s_off],
                    scales_raw[s_off + 1],
                    scales_raw[s_off + 2],
                    scales_raw[s_off + 3],
                ]);
                for (d, &qb) in dst_chunk.iter_mut().zip(q_chunk.iter()) {
                    *d = f32::from(qb as i8) * scale;
                }
            }
        }
        SnapshotWireFormat::Hybrid => unreachable!("Hybrid must resolve per-tensor before decode"),
    }
}

fn decode_wire_floats_into(
    head: &[u8],
    count: usize,
    fmt: SnapshotWireFormat,
    mut out: Vec<f32>,
) -> Vec<f32> {
    out.clear();
    if count == 0 {
        return out;
    }
    if out.capacity() < count {
        out.reserve_exact(count);
    }
    // SAFETY: `f32` has no drop glue and `decode_wire_floats_into_slice` overwrites
    // every element in `[0..count)` before returning.
    unsafe {
        out.set_len(count);
    }
    decode_wire_floats_into_slice(head, &mut out[..count], fmt);
    out
}

fn take_best_fit_buf(recycle: &mut Vec<Vec<f32>>, count: usize) -> Option<Vec<f32>> {
    if recycle.is_empty() {
        return None;
    }
    let mut best_idx: Option<usize> = None;
    let mut best_cap = usize::MAX;
    for (idx, v) in recycle.iter().enumerate() {
        let cap = v.capacity();
        if cap == count {
            return Some(recycle.swap_remove(idx));
        }
        if cap > count && cap < best_cap {
            best_cap = cap;
            best_idx = Some(idx);
        }
    }
    best_idx.map(|idx| recycle.swap_remove(idx))
}

fn take_largest_buf(recycle: &mut Vec<Vec<f32>>) -> Vec<f32> {
    if recycle.is_empty() {
        return Vec::new();
    }
    let mut best_idx = 0usize;
    let mut best_cap = recycle[0].capacity();
    for (idx, v) in recycle.iter().enumerate().skip(1) {
        let cap = v.capacity();
        if cap > best_cap {
            best_cap = cap;
            best_idx = idx;
        }
    }
    recycle.swap_remove(best_idx)
}

#[inline]
fn write_cursor_bytes(out: &mut [u8], pos: &mut usize, src: &[u8]) {
    if src.is_empty() {
        return;
    }
    let end = *pos + src.len();
    out[*pos..end].copy_from_slice(src);
    *pos = end;
}

#[inline]
fn write_cursor_le<T: rlx_ir::bytes::LeBytes>(out: &mut [u8], pos: &mut usize, slice: &[T]) {
    if slice.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(slice);
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
        write_cursor_bytes(out, pos, bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        compile_error!("RLXQ4SN1 raw slice framing requires a little-endian target");
    }
}

#[inline]
fn write_cursor_str(out: &mut [u8], pos: &mut usize, s: &str) {
    let raw = s.as_bytes();
    let len = u32::try_from(raw.len()).expect("RLXQ4SN1 string exceeds u32::MAX");
    write_cursor_le(out, pos, &[len]);
    write_cursor_bytes(out, pos, raw);
}

#[inline]
fn read_slice_le<T: rlx_ir::bytes::LeBytes + Default + Clone>(
    bytes: &[u8],
    count: usize,
) -> anyhow::Result<(Vec<T>, &[u8])> {
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 slice length overflow"))?;
    if bytes.len() < byte_len {
        anyhow::bail!(
            "RLXQ4SN1 truncated payload: expected {byte_len} bytes, got {}",
            bytes.len()
        );
    }
    let (head, rest) = bytes.split_at(byte_len);
    if count == 0 {
        return Ok((Vec::new(), rest));
    }
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![T::default(); count];
        // SAFETY: `head` has `byte_len` initialized bytes and `out` has
        // exclusive storage of `byte_len` bytes; `copy_nonoverlapping` handles
        // arbitrary 1-byte source alignment and `T: LeBytes` accepts all bits.
        unsafe {
            std::ptr::copy_nonoverlapping(head.as_ptr(), out.as_mut_ptr().cast::<u8>(), byte_len);
        }
        Ok((out, rest))
    }
    #[cfg(not(target_endian = "little"))]
    {
        Ok((rlx_ir::bytes::decode_le_vec::<T>(head), rest))
    }
}

#[inline]
fn read_u8(bytes: &[u8]) -> anyhow::Result<(u8, &[u8])> {
    let (&b, rest) = bytes
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("RLXQ4SN1 truncated u8"))?;
    Ok((b, rest))
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> anyhow::Result<(u32, &[u8])> {
    let (v, rest) = read_slice_le::<u32>(bytes, 1)?;
    Ok((v[0], rest))
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> anyhow::Result<(u64, &[u8])> {
    let (v, rest) = read_slice_le::<u64>(bytes, 1)?;
    Ok((v[0], rest))
}

#[inline]
fn read_str_ref(bytes: &[u8]) -> anyhow::Result<(&str, &[u8])> {
    let (len, rest) = read_u32_le(bytes)?;
    let n = len as usize;
    if rest.len() < n {
        anyhow::bail!(
            "RLXQ4SN1 truncated string: expected {n} bytes, got {}",
            rest.len()
        );
    }
    let (raw, tail) = rest.split_at(n);
    let s = std::str::from_utf8(raw)
        .map_err(|e| anyhow::anyhow!("RLXQ4SN1 invalid UTF-8 string: {e}"))?;
    Ok((s, tail))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireTensorSlice<'a> {
    pub src: &'a [u8],
    pub count: usize,
    pub fmt: SnapshotWireFormat,
}

#[derive(Debug, Clone)]
pub struct SessionWireView<'a> {
    pub past_len: usize,
    pub layers_k: Vec<WireTensorSlice<'a>>,
    pub layers_v: Vec<WireTensorSlice<'a>>,
    pub layers_kv_base: Vec<usize>,
    pub tokens: Vec<u32>,
    pub extra_tensors: Vec<(&'a str, WireTensorSlice<'a>)>,
    pub u32_vecs: Vec<(&'a str, Vec<u32>)>,
    pub scalars: Vec<(&'a str, u64)>,
    pub last_logits: Option<WireTensorSlice<'a>>,
    pub has_extra: bool,
    pub total_floats: usize,
}

pub struct SessionWireExportParts<'a> {
    pub past_len: usize,
    pub layers_k: &'a [&'a [f32]],
    pub layers_v: &'a [&'a [f32]],
    pub layers_kv_base: &'a [usize],
    pub tokens: &'a [u32],
    pub extra_tensors: &'a [(&'a str, &'a [f32])],
    pub u32_vecs: &'a [(&'a str, &'a [u32])],
    pub scalars: &'a [(&'a str, u64)],
    pub last_logits: Option<&'a [f32]>,
    pub has_extra: bool,
}

impl SessionSnapshot {
    pub fn new(kv: crate::kv_cache::LayerKvCache, tokens: Vec<u32>) -> Self {
        Self {
            kv,
            tokens,
            extra: None,
        }
    }

    pub fn with_extra(
        kv: crate::kv_cache::LayerKvCache,
        tokens: Vec<u32>,
        extra: SessionExtraState,
    ) -> Self {
        Self {
            kv,
            tokens,
            extra: Some(extra),
        }
    }

    /// Approximate heap payload size in bytes across KV, token history, and auxiliary state.
    pub fn byte_len(&self) -> usize {
        let kv_elems: usize = self.kv.layers_k.iter().map(Vec::len).sum::<usize>()
            + self.kv.layers_v.iter().map(Vec::len).sum::<usize>();
        kv_elems * std::mem::size_of::<f32>()
            + self.tokens.len() * std::mem::size_of::<u32>()
            + self.extra.as_ref().map_or(0, SessionExtraState::byte_len)
    }

    /// Serialize this snapshot into raw uncompressed `RLXQ4SN1` binary wire framing (`F32`).
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        self.to_wire_bytes_with_format(SnapshotWireFormat::F32)
    }

    /// Serialize this snapshot into `RLXQ4SN1` binary wire framing using `fmt`.
    pub fn to_wire_bytes_with_format(&self, fmt: SnapshotWireFormat) -> Vec<u8> {
        let mut out = Vec::new();
        let n = self.to_wire_bytes_with_format_into(fmt, &mut out);
        out.truncate(n);
        out
    }

    /// Serialize borrowed snapshot slices directly into `out` using `fmt`,
    /// avoiding any intermediate owned [`SessionSnapshot`] copy.
    pub fn write_wire_parts_into(
        parts: &SessionWireExportParts<'_>,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> usize {
        let n_layers = parts.layers_k.len();
        assert_eq!(
            parts.layers_v.len(),
            n_layers,
            "RLXQ4SN1 requires matching layers_k and layers_v lengths"
        );
        let n_kv_base = parts.layers_kv_base.len();
        let flags = u32::from(parts.has_extra) | fmt.flag_bits();
        let kv_fmt = fmt.resolve_tensor_format(true);

        let mut total_bytes = 8 + 4 * 4 + 2 * 8;
        total_bytes += n_layers * 16;
        let mut total_floats = 0usize;
        for (k, v) in parts.layers_k.iter().zip(parts.layers_v.iter()) {
            total_floats += k.len() + v.len();
            total_bytes +=
                wire_floats_byte_len(k.len(), kv_fmt) + wire_floats_byte_len(v.len(), kv_fmt);
        }
        total_bytes += n_kv_base * std::mem::size_of::<u64>();
        total_bytes += parts.tokens.len() * std::mem::size_of::<u32>();
        if parts.has_extra {
            total_bytes += 13;
            for &(name, t) in parts.extra_tensors {
                let tfmt = fmt.resolve_tensor_format(name.starts_with("dflash.kv."));
                total_floats += t.len();
                total_bytes += 4 + name.len() + 8 + wire_floats_byte_len(t.len(), tfmt);
            }
            for &(name, v) in parts.u32_vecs {
                total_bytes += 4 + name.len() + 8 + v.len() * std::mem::size_of::<u32>();
            }
            for &(name, _) in parts.scalars {
                total_bytes += 4 + name.len() + 8;
            }
            if let Some(l) = parts.last_logits {
                total_bytes += 8 + l.len() * std::mem::size_of::<f32>();
            }
        }

        if total_bytes > out.len() {
            out.resize(total_bytes, 0);
        }
        let dst_all = &mut out[..total_bytes];
        let mut pos = 0usize;
        write_cursor_bytes(dst_all, &mut pos, SESSION_SNAPSHOT_WIRE_MAGIC);
        let hdr_u32 = [
            SESSION_SNAPSHOT_WIRE_VERSION,
            flags,
            u32::try_from(n_layers).expect("RLXQ4SN1 layer count exceeds u32::MAX"),
            u32::try_from(n_kv_base).expect("RLXQ4SN1 kv_base count exceeds u32::MAX"),
        ];
        write_cursor_le(dst_all, &mut pos, &hdr_u32);
        let hdr_u64 = [parts.past_len as u64, parts.tokens.len() as u64];
        write_cursor_le(dst_all, &mut pos, &hdr_u64);

        let n_extra_tensors = if parts.has_extra {
            parts.extra_tensors.len()
        } else {
            0
        };
        let mut tasks: Vec<(&[f32], usize, usize, SnapshotWireFormat)> =
            Vec::with_capacity(n_layers * 2 + n_extra_tensors);

        for (&k, &v) in parts.layers_k.iter().zip(parts.layers_v.iter()) {
            let kv_lens = [k.len() as u64, v.len() as u64];
            write_cursor_le(dst_all, &mut pos, &kv_lens);
            let k_blen = wire_floats_byte_len(k.len(), kv_fmt);
            if k_blen > 0 {
                tasks.push((k, pos, k_blen, kv_fmt));
                pos += k_blen;
            }
            let v_blen = wire_floats_byte_len(v.len(), kv_fmt);
            if v_blen > 0 {
                tasks.push((v, pos, v_blen, kv_fmt));
                pos += v_blen;
            }
        }

        for &b in parts.layers_kv_base {
            write_cursor_le(dst_all, &mut pos, &[b as u64]);
        }
        write_cursor_le(dst_all, &mut pos, parts.tokens);

        if parts.has_extra {
            let counts = [
                u32::try_from(parts.extra_tensors.len())
                    .expect("RLXQ4SN1 tensor count exceeds u32::MAX"),
                u32::try_from(parts.u32_vecs.len())
                    .expect("RLXQ4SN1 u32_vec count exceeds u32::MAX"),
                u32::try_from(parts.scalars.len())
                    .expect("RLXQ4SN1 scalar count exceeds u32::MAX"),
            ];
            write_cursor_le(dst_all, &mut pos, &counts);
            for &(name, t) in parts.extra_tensors {
                write_cursor_str(dst_all, &mut pos, name);
                write_cursor_le(dst_all, &mut pos, &[t.len() as u64]);
                let tfmt = fmt.resolve_tensor_format(name.starts_with("dflash.kv."));
                let blen = wire_floats_byte_len(t.len(), tfmt);
                if blen > 0 {
                    tasks.push((t, pos, blen, tfmt));
                    pos += blen;
                }
            }
            for &(name, v) in parts.u32_vecs {
                write_cursor_str(dst_all, &mut pos, name);
                write_cursor_le(dst_all, &mut pos, &[v.len() as u64]);
                write_cursor_le(dst_all, &mut pos, v);
            }
            for &(name, val) in parts.scalars {
                write_cursor_str(dst_all, &mut pos, name);
                write_cursor_le(dst_all, &mut pos, &[val]);
            }
            match parts.last_logits {
                Some(logits) => {
                    write_cursor_bytes(dst_all, &mut pos, &[1u8]);
                    write_cursor_le(dst_all, &mut pos, &[logits.len() as u64]);
                    write_cursor_le(dst_all, &mut pos, logits);
                }
                None => write_cursor_bytes(dst_all, &mut pos, &[0u8]),
            }
        }
        debug_assert_eq!(pos, total_bytes);

        let n_workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(PARALLEL_WIRE_MAX_THREADS);
        if total_floats < PARALLEL_WIRE_MIN_FLOATS || tasks.len() <= 1 || n_workers <= 1 {
            for (src, start, len, tfmt) in tasks {
                write_wire_floats_into(&mut dst_all[start..start + len], src, tfmt);
            }
            return total_bytes;
        }

        let mut jobs: Vec<(&[f32], &mut [u8], SnapshotWireFormat)> = Vec::with_capacity(tasks.len());
        let mut cursor = dst_all;
        let mut base = 0usize;
        for (src, start, len, tfmt) in tasks {
            let (_, rest) = cursor.split_at_mut(start - base);
            let (dst, tail) = rest.split_at_mut(len);
            jobs.push((src, dst, tfmt));
            cursor = tail;
            base = start + len;
        }
        jobs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut buckets: Vec<(usize, Vec<(&[f32], &mut [u8], SnapshotWireFormat)>)> =
            (0..n_workers).map(|_| (0usize, Vec::new())).collect();
        for job in jobs {
            let best = buckets
                .iter()
                .enumerate()
                .min_by_key(|(_, (w, _))| *w)
                .map(|(i, _)| i)
                .unwrap_or(0);
            buckets[best].0 += job.0.len();
            buckets[best].1.push(job);
        }
        std::thread::scope(|s| {
            for (_, worker_jobs) in buckets {
                if worker_jobs.is_empty() {
                    continue;
                }
                s.spawn(move || {
                    for (src, dst, tfmt) in worker_jobs {
                        write_wire_floats_into(dst, src, tfmt);
                    }
                });
            }
        });
        total_bytes
    }

    /// Serialize this snapshot into `out` using `fmt`, retaining `out`'s high-water
    /// length/capacity (only calling `resize` when `total_bytes > out.len()`).
    /// Returns the number of wire bytes written (`&out[..returned]`).
    pub fn to_wire_bytes_with_format_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> usize {
        let layers_k: Vec<&[f32]> = self.kv.layers_k.iter().map(Vec::as_slice).collect();
        let layers_v: Vec<&[f32]> = self.kv.layers_v.iter().map(Vec::as_slice).collect();
        let extra_tensors: Vec<(&str, &[f32])> = self
            .extra
            .as_ref()
            .map(|ex| {
                ex.tensors
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_slice()))
                    .collect()
            })
            .unwrap_or_default();
        let u32_vecs: Vec<(&str, &[u32])> = self
            .extra
            .as_ref()
            .map(|ex| {
                ex.u32_vecs
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_slice()))
                    .collect()
            })
            .unwrap_or_default();
        let scalars: Vec<(&str, u64)> = self
            .extra
            .as_ref()
            .map(|ex| ex.scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect())
            .unwrap_or_default();
        let last_logits = self
            .extra
            .as_ref()
            .and_then(|ex| ex.last_logits.as_deref());
        let parts = SessionWireExportParts {
            past_len: self.kv.past_len,
            layers_k: &layers_k,
            layers_v: &layers_v,
            layers_kv_base: &self.kv.layers_kv_base,
            tokens: &self.tokens,
            extra_tensors: &extra_tensors,
            u32_vecs: &u32_vecs,
            scalars: &scalars,
            last_logits,
            has_extra: self.extra.is_some(),
        };
        Self::write_wire_parts_into(&parts, fmt, out)
    }

    /// Deserialize `RLXQ4SN1` binary wire framing (`F32`, `Bf16`, `Q8`, or `Hybrid`) into a [`SessionSnapshot`].
    pub fn from_wire_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let mut recycle = Vec::new();
        Self::from_wire_bytes_into(bytes, &mut recycle)
    }

    /// Parse `RLXQ4SN1` binary wire framing into zero-copy tensor byte slices
    /// without allocating or decoding `Vec<f32>` buffers.
    pub fn parse_wire_view<'a>(bytes: &'a [u8]) -> anyhow::Result<SessionWireView<'a>> {
        if bytes.len() < 40 {
            anyhow::bail!(
                "RLXQ4SN1 header too short: expected >= 40 bytes, got {}",
                bytes.len()
            );
        }
        let (magic, rest) = bytes.split_at(8);
        if magic != SESSION_SNAPSHOT_WIRE_MAGIC {
            anyhow::bail!("RLXQ4SN1 bad magic: expected RLXQ4SN1, got {magic:?}");
        }
        let (hdr_u32, rest) = read_slice_le::<u32>(rest, 4)?;
        let [version, flags, n_layers_u32, n_kv_base_u32] =
            [hdr_u32[0], hdr_u32[1], hdr_u32[2], hdr_u32[3]];
        if version != SESSION_SNAPSHOT_WIRE_VERSION {
            anyhow::bail!("RLXQ4SN1 unsupported version {version}");
        }
        if flags & !SNAPSHOT_WIRE_FLAGS_KNOWN != 0 {
            anyhow::bail!("RLXQ4SN1 unsupported flags {flags:#x}");
        }
        let fmt_bits = flags & (SNAPSHOT_WIRE_FLAG_BF16 | SNAPSHOT_WIRE_FLAG_Q8 | SNAPSHOT_WIRE_FLAG_HYBRID);
        let fmt = match fmt_bits {
            0 => SnapshotWireFormat::F32,
            SNAPSHOT_WIRE_FLAG_BF16 => SnapshotWireFormat::Bf16,
            SNAPSHOT_WIRE_FLAG_Q8 => SnapshotWireFormat::Q8,
            SNAPSHOT_WIRE_FLAG_HYBRID => SnapshotWireFormat::Hybrid,
            _ => anyhow::bail!("RLXQ4SN1 conflicting float format flags {flags:#x}"),
        };
        let has_extra = (flags & SNAPSHOT_WIRE_FLAG_HAS_EXTRA) != 0;
        let kv_fmt = fmt.resolve_tensor_format(true);
        let (hdr_u64, mut rest) = read_slice_le::<u64>(rest, 2)?;
        let past_len = usize::try_from(hdr_u64[0])
            .map_err(|_| anyhow::anyhow!("RLXQ4SN1 past_len overflow"))?;
        let n_tokens = usize::try_from(hdr_u64[1])
            .map_err(|_| anyhow::anyhow!("RLXQ4SN1 token count overflow"))?;
        let n_layers = n_layers_u32 as usize;
        let n_kv_base = n_kv_base_u32 as usize;

        let mut layers_k = Vec::with_capacity(n_layers);
        let mut layers_v = Vec::with_capacity(n_layers);
        let mut total_floats = 0usize;

        for _ in 0..n_layers {
            let (kv_lens, r) = read_slice_le::<u64>(rest, 2)?;
            let k_len = usize::try_from(kv_lens[0])
                .map_err(|_| anyhow::anyhow!("RLXQ4SN1 k_len overflow"))?;
            let v_len = usize::try_from(kv_lens[1])
                .map_err(|_| anyhow::anyhow!("RLXQ4SN1 v_len overflow"))?;
            let (k_src, r) = skip_wire_floats(r, k_len, kv_fmt)?;
            let (v_src, r) = skip_wire_floats(r, v_len, kv_fmt)?;
            total_floats += k_len + v_len;
            layers_k.push(WireTensorSlice {
                src: k_src,
                count: k_len,
                fmt: kv_fmt,
            });
            layers_v.push(WireTensorSlice {
                src: v_src,
                count: v_len,
                fmt: kv_fmt,
            });
            rest = r;
        }

        let (bases_u64, r) = read_slice_le::<u64>(rest, n_kv_base)?;
        let layers_kv_base: Vec<usize> = bases_u64
            .into_iter()
            .map(|x| usize::try_from(x).map_err(|_| anyhow::anyhow!("RLXQ4SN1 kv_base overflow")))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let (tokens, mut rest) = read_slice_le::<u32>(r, n_tokens)?;

        let mut extra_tensors = Vec::new();
        let mut u32_vecs = Vec::new();
        let mut scalars = Vec::new();
        let mut last_logits = None;

        if has_extra {
            let (counts, r) = read_slice_le::<u32>(rest, 3)?;
            let (n_tensors, n_u32_vecs, n_scalars) =
                (counts[0] as usize, counts[1] as usize, counts[2] as usize);
            rest = r;

            extra_tensors.reserve(n_tensors);
            for _ in 0..n_tensors {
                let (name, r) = read_str_ref(rest)?;
                let (len, r) = read_u64_le(r)?;
                let elem_len = usize::try_from(len)
                    .map_err(|_| anyhow::anyhow!("RLXQ4SN1 tensor len overflow"))?;
                let tfmt = fmt.resolve_tensor_format(name.starts_with("dflash.kv."));
                let (t_src, r) = skip_wire_floats(r, elem_len, tfmt)?;
                total_floats += elem_len;
                extra_tensors.push((
                    name,
                    WireTensorSlice {
                        src: t_src,
                        count: elem_len,
                        fmt: tfmt,
                    },
                ));
                rest = r;
            }

            u32_vecs.reserve(n_u32_vecs);
            for _ in 0..n_u32_vecs {
                let (name, r) = read_str_ref(rest)?;
                let (len, r) = read_u64_le(r)?;
                let elem_len = usize::try_from(len)
                    .map_err(|_| anyhow::anyhow!("RLXQ4SN1 u32_vec len overflow"))?;
                let (vals, r) = read_slice_le::<u32>(r, elem_len)?;
                u32_vecs.push((name, vals));
                rest = r;
            }

            scalars.reserve(n_scalars);
            for _ in 0..n_scalars {
                let (name, r) = read_str_ref(rest)?;
                let (val, r) = read_u64_le(r)?;
                scalars.push((name, val));
                rest = r;
            }

            let (has_logits, r) = read_u8(rest)?;
            let (l_slice, r) = match has_logits {
                0 => (None, r),
                1 => {
                    let (len, r) = read_u64_le(r)?;
                    let elem_len = usize::try_from(len)
                        .map_err(|_| anyhow::anyhow!("RLXQ4SN1 logits len overflow"))?;
                    let (l_src, r) = skip_wire_floats(r, elem_len, SnapshotWireFormat::F32)?;
                    total_floats += elem_len;
                    (
                        Some(WireTensorSlice {
                            src: l_src,
                            count: elem_len,
                            fmt: SnapshotWireFormat::F32,
                        }),
                        r,
                    )
                }
                other => anyhow::bail!("RLXQ4SN1 invalid last_logits tag {other}"),
            };
            last_logits = l_slice;
            rest = r;
        }

        if !rest.is_empty() {
            anyhow::bail!("RLXQ4SN1 trailing {} unparsed byte(s)", rest.len());
        }

        Ok(SessionWireView {
            past_len,
            layers_k,
            layers_v,
            layers_kv_base,
            tokens,
            extra_tensors,
            u32_vecs,
            scalars,
            last_logits,
            has_extra,
            total_floats,
        })
    }

    /// Deserialize `RLXQ4SN1` binary wire framing into a [`SessionSnapshot`], reusing
    /// `f32` buffers from `recycle` (exact match, then smallest fitting capacity, then
    /// largest remaining buffer) to avoid fresh `mmap`/`munmap` allocations.
    pub fn from_wire_bytes_into(
        bytes: &[u8],
        recycle: &mut Vec<Vec<f32>>,
    ) -> anyhow::Result<Self> {
        let view = Self::parse_wire_view(bytes)?;
        let n_layers = view.layers_k.len();
        let total_floats = view.total_floats;

        enum DecodeTarget {
            K(usize),
            V(usize),
            Extra(usize),
            LastLogits,
        }
        struct DecodeTask<'a> {
            target: DecodeTarget,
            src: &'a [u8],
            count: usize,
            fmt: SnapshotWireFormat,
        }

        let mut layers_k: Vec<Vec<f32>> = vec![Vec::new(); n_layers];
        let mut layers_v: Vec<Vec<f32>> = vec![Vec::new(); n_layers];
        let mut decode_tasks: Vec<DecodeTask<'_>> = Vec::with_capacity(n_layers * 2);

        for (li, (k, v)) in view.layers_k.iter().zip(view.layers_v.iter()).enumerate() {
            if k.count > 0 {
                decode_tasks.push(DecodeTask {
                    target: DecodeTarget::K(li),
                    src: k.src,
                    count: k.count,
                    fmt: k.fmt,
                });
            }
            if v.count > 0 {
                decode_tasks.push(DecodeTask {
                    target: DecodeTarget::V(li),
                    src: v.src,
                    count: v.count,
                    fmt: v.fmt,
                });
            }
        }

        let mut extra = if view.has_extra {
            let mut tensors: Vec<(String, Vec<f32>)> = Vec::with_capacity(view.extra_tensors.len());
            for (ti, (name, w)) in view.extra_tensors.iter().enumerate() {
                tensors.push(((*name).to_owned(), Vec::new()));
                if w.count > 0 {
                    decode_tasks.push(DecodeTask {
                        target: DecodeTarget::Extra(ti),
                        src: w.src,
                        count: w.count,
                        fmt: w.fmt,
                    });
                }
            }
            let u32_vecs = view
                .u32_vecs
                .into_iter()
                .map(|(n, v)| (n.to_owned(), v))
                .collect();
            let scalars = view
                .scalars
                .into_iter()
                .map(|(n, v)| (n.to_owned(), v))
                .collect();
            let last_logits = view.last_logits.map(|w| {
                if w.count > 0 {
                    decode_tasks.push(DecodeTask {
                        target: DecodeTarget::LastLogits,
                        src: w.src,
                        count: w.count,
                        fmt: w.fmt,
                    });
                }
                Vec::new()
            });
            Some(SessionExtraState {
                tensors,
                u32_vecs,
                scalars,
                last_logits,
            })
        } else {
            None
        };

        // Sort largest-first so best-fit recycling gives big tensors zero-realloc hits first.
        decode_tasks.sort_by(|a, b| b.count.cmp(&a.count));
        let mut assigned: Vec<Option<Vec<f32>>> = (0..decode_tasks.len()).map(|_| None).collect();
        if !recycle.is_empty() {
            for (i, task) in decode_tasks.iter().enumerate() {
                assigned[i] = take_best_fit_buf(recycle, task.count);
            }
        }
        let mut tasks_with_bufs: Vec<(DecodeTask<'_>, Vec<f32>)> = decode_tasks
            .into_iter()
            .zip(assigned)
            .map(|(task, buf)| {
                let b = match buf {
                    Some(v) => v,
                    None => take_largest_buf(recycle),
                };
                (task, b)
            })
            .collect();

        let n_workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(PARALLEL_WIRE_MAX_THREADS);
        if total_floats < PARALLEL_WIRE_MIN_FLOATS || tasks_with_bufs.len() <= 1 || n_workers <= 1 {
            for (task, buf) in tasks_with_bufs {
                let decoded = decode_wire_floats_into(task.src, task.count, task.fmt, buf);
                match task.target {
                    DecodeTarget::K(li) => layers_k[li] = decoded,
                    DecodeTarget::V(li) => layers_v[li] = decoded,
                    DecodeTarget::Extra(ti) => {
                        extra.as_mut().expect("extra present").tensors[ti].1 = decoded;
                    }
                    DecodeTarget::LastLogits => {
                        extra.as_mut().expect("extra present").last_logits = Some(decoded);
                    }
                }
            }
        } else {
            let mut buckets: Vec<(usize, Vec<(DecodeTask<'_>, Vec<f32>)>)> =
                (0..n_workers).map(|_| (0usize, Vec::new())).collect();
            for item in tasks_with_bufs.drain(..) {
                let best = buckets
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (w, _))| *w)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                buckets[best].0 += item.0.count;
                buckets[best].1.push(item);
            }
            let decoded_batches: Vec<Vec<(DecodeTarget, Vec<f32>)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                for (_, wtasks) in buckets {
                    if wtasks.is_empty() {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(wtasks.len());
                        for (task, buf) in wtasks {
                            out.push((
                                task.target,
                                decode_wire_floats_into(task.src, task.count, task.fmt, buf),
                            ));
                        }
                        out
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("RLXQ4SN1 parallel decode panicked"))
                    .collect()
            });
            for batch in decoded_batches {
                for (target, decoded) in batch {
                    match target {
                        DecodeTarget::K(li) => layers_k[li] = decoded,
                        DecodeTarget::V(li) => layers_v[li] = decoded,
                        DecodeTarget::Extra(ti) => {
                            extra.as_mut().expect("extra present").tensors[ti].1 = decoded;
                        }
                        DecodeTarget::LastLogits => {
                            extra.as_mut().expect("extra present").last_logits = Some(decoded);
                        }
                    }
                }
            }
        }

        Ok(Self {
            kv: crate::kv_cache::LayerKvCache {
                past_len: view.past_len,
                layers_k,
                layers_v,
                layers_kv_base: view.layers_kv_base,
            },
            tokens: view.tokens,
            extra,
        })
    }

    /// Extract and clear all `f32` buffers into `pool` (retaining capacity)
    /// for park-buffer recycling.
    pub fn recycle_buffers_into(self, pool: &mut Vec<Vec<f32>>) {
        for mut v in self.kv.layers_k {
            if v.capacity() > 0 {
                v.clear();
                pool.push(v);
            }
        }
        for mut v in self.kv.layers_v {
            if v.capacity() > 0 {
                v.clear();
                pool.push(v);
            }
        }
        if let Some(extra) = self.extra {
            extra.recycle_into(pool);
        }
    }
}

/// Minimal per-family runner interface used by `auto_dispatch` and
/// the `rlx-text` / `skill` integration.
///
/// Implementations must be `Send` so the boxed trait can move across
/// threads (e.g. when a server runs inference on a worker pool).
/// `Sync` is intentionally not required — runners hold mutable
/// per-call compile / cache state.
pub trait LmRunner: Send {
    /// Short family identifier (`"qwen3"`, `"llama32"`, `"gemma"`).
    fn family(&self) -> &'static str;

    /// LM head vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Run prefill on `prompt_ids` and return last-token logits.
    fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>>;

    /// The logits after each of `new` following `prefix` (row `i`: after
    /// `new[..=i]`): what a speculative decoder checks its drafts with. The
    /// default asks [`Self::predict_logits`] token by token; a runner that
    /// can feed several tokens a run overrides it.
    fn extend_logits(&mut self, prefix: &[u32], new: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut ctx = prefix.to_vec();
        let mut out = Vec::with_capacity(new.len());
        for &t in new {
            ctx.push(t);
            out.push(self.predict_logits(&ctx)?);
        }
        Ok(out)
    }

    /// Generate up to `n_new` tokens after `prompt_ids` using greedy
    /// (argmax) sampling. The default impl re-prefills on the full
    /// context each step — per-family runners should override with
    /// their cached decode fast path.
    ///
    /// `on_token` returns `true` to continue, `false` to stop.
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        let mut context: Vec<u32> = prompt_ids.to_vec();
        let mut produced: Vec<u32> = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            let logits = self.predict_logits(&context)?;
            let next = argmax_u32(&logits);
            produced.push(next);
            let cont = on_token(next);
            context.push(next);
            if !cont {
                break;
            }
        }
        Ok(produced)
    }

    /// Greedy generation after each of `prompts`: up to `n_new` tokens
    /// each, a sequence ending at its first id in `stop` (left out). The
    /// default runs them one after another; a runner with a batched step
    /// decodes them together.
    fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        n_new: usize,
        stop: &[u32],
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        prompts
            .iter()
            .map(|p| {
                let mut out = self.generate(p, n_new, &mut |t| !stop.contains(&t))?;
                if out.last().is_some_and(|t| stop.contains(t)) {
                    out.pop();
                }
                Ok(out)
            })
            .collect()
    }

    /// Beam search after `prompt`: the best of `beams` hypotheses kept
    /// each step ([`beam_search`]), up to `n_new` tokens, a hypothesis ending
    /// at an id in `stop` (left out). The default extends each hypothesis
    /// through [`Self::predict_logits`] on its whole context (correct, a
    /// prompt's work a token); a runner with a batched step keeps the beams
    /// in it.
    fn generate_beam(
        &mut self,
        prompt: &[u32],
        beams: usize,
        n_new: usize,
        stop: &[u32],
        length_penalty: f32,
    ) -> anyhow::Result<Vec<u32>> {
        let first = self.predict_logits(prompt)?;
        let mut contexts: Vec<Vec<u32>> = vec![prompt.to_vec()];
        beam_search(
            &first,
            beams,
            n_new,
            stop,
            length_penalty,
            |parents, tokens| {
                contexts = parents
                    .iter()
                    .zip(tokens)
                    .map(|(&p, &t)| {
                        let mut c = contexts[p].clone();
                        c.push(t);
                        c
                    })
                    .collect();
                contexts.iter().map(|c| self.predict_logits(c)).collect()
            },
        )
    }

    /// Log-probability of each token of `continuation` after `prompt`
    /// (teacher forcing): one value per continuation token. The default
    /// steps [`Self::predict_logits`] over the growing context, which a
    /// runner with a cache continues from it (one decode step a token).
    fn score_continuation(
        &mut self,
        prompt: &[u32],
        continuation: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        let mut context = prompt.to_vec();
        let mut out = Vec::with_capacity(continuation.len());
        for &t in continuation {
            let logits = self.predict_logits(&context)?;
            out.push(log_softmax_at(&logits, t as usize)?);
            context.push(t);
        }
        Ok(out)
    }

    /// Continuous batching: room for `slots` sequences decoded together,
    /// which requests join ([`Self::serve_add`]) and leave
    /// ([`Self::serve_remove`]) between steps. Default: unsupported.
    fn serve_open(&mut self, _slots: usize) -> anyhow::Result<()> {
        Err(anyhow::anyhow!(
            "{} serves no batch of requests",
            self.family()
        ))
    }

    /// A request in a free slot; its slot. Its prompt goes in a token a
    /// step, from the batch's current position.
    fn serve_add(&mut self, _prompt: &[u32]) -> anyhow::Result<usize> {
        Err(anyhow::anyhow!(
            "{} serves no batch of requests",
            self.family()
        ))
    }

    /// One step of every request in the batch: `(slot, token)` for each
    /// whose prompt is in (its greedy next token, which it is fed next).
    fn serve_step(&mut self) -> anyhow::Result<Vec<(usize, u32)>> {
        Err(anyhow::anyhow!(
            "{} serves no batch of requests",
            self.family()
        ))
    }

    /// The request in `slot` is done; the slot takes the next.
    fn serve_remove(&mut self, _slot: usize) {}

    /// Prefill `ids` with `media` (images, …) in place of their placeholder
    /// tokens: each run of a media kind's placeholder id becomes as many
    /// positions as the media's embedding has rows. The prompt as decoding
    /// continues it (the placeholders expanded), and the next position's
    /// logits. The default takes no media.
    fn prefill_with_media(
        &mut self,
        _ids: &[u32],
        _media: &[crate::model::Tensor],
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        Err(anyhow::anyhow!(
            "{} takes no images or other media",
            self.family()
        ))
    }

    /// Prefill `prompt_ids`, seed the decode KV cache, and return the
    /// last-position logits `[vocab]`. Together with `decode_logits` this
    /// gives a **host-driven** decode loop: the caller owns sampling, logit
    /// bias, log-probs, and stop detection (used by the HTTP server). The
    /// default reports unsupported so existing runners keep compiling.
    fn prefill_logits(&mut self, _prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        Err(anyhow::anyhow!(
            "{}: host-driven logits decode (prefill_logits) unsupported — wrap \
             this runner in `HostDriven` for a correct, slower version, or \
             forward the family's own cached pair",
            self.family()
        ))
    }

    /// Feed one token, advance the KV cache, and return the next-position
    /// logits `[vocab]`. See [`LmRunner::prefill_logits`]. Default: unsupported.
    fn decode_logits(&mut self, _token: u32) -> anyhow::Result<Vec<f32>> {
        Err(anyhow::anyhow!(
            "{}: host-driven logits decode (decode_logits) unsupported — wrap \
             this runner in `HostDriven` for a correct, slower version, or \
             forward the family's own cached pair",
            self.family()
        ))
    }

    /// Whether this runner supports incremental single-token [`Self::decode_logits`].
    /// Prefill-only disaggregated workers return `false` so servers skip trailing
    /// decode commits on `max_tokens == 1`.
    fn supports_decode(&self) -> bool {
        true
    }

    /// Register a callback fired at multimodal-generation **phase boundaries** —
    /// `"vision"` before the image is encoded and `"prefill"` before the LM
    /// prefill — so callers can surface real progress during the pre-token
    /// lead-in (vision encode + prefill are otherwise one opaque blocking call).
    /// Default: no-op (text-only runners ignore it). Pass `None` to clear.
    fn set_multimodal_phase_callback(
        &mut self,
        _cb: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,
    ) {
    }

    /// Prefill `prompt` reusing a session snapshot that already covers its
    /// first `reuse_len` tokens — only the suffix is processed. Returns the
    /// last-position logits. The default ignores the snapshot and does a full
    /// prefill, so callers always get correct logits even without reuse.
    fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        _snap: &SessionSnapshot,
        _reuse_len: usize,
    ) -> anyhow::Result<Vec<f32>> {
        self.prefill_logits(prompt)
    }

    /// Snapshot this runner's decode session (KV cache + token history) for
    /// prompt-cache reuse. `None` ⇒ the family doesn't support it.
    fn export_session(&self) -> Option<SessionSnapshot> {
        None
    }

    /// Snapshot this runner's decode session using recycled `f32` buffers from
    /// `recycle` (popping suitable-capacity buffers before allocating) to avoid
    /// first-touch page-fault stalls on large host snapshots.
    fn export_session_into(&self, _recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        self.export_session()
    }

    /// Zero-copy serialize this runner's live session directly into `out`.
    fn export_session_wire_into(
        &self,
        _fmt: SnapshotWireFormat,
        _out: &mut Vec<u8>,
    ) -> Option<usize> {
        None
    }

    /// Zero-copy serialize ONLY captured `dflash.taps` pre-seed metadata into `out`
    /// for pipelined RDMA overlap with target KV transfer.
    fn export_taps_preseed_wire_into(
        &self,
        _fmt: SnapshotWireFormat,
        _out: &mut Vec<u8>,
    ) -> Option<usize> {
        None
    }

    /// Zero-copy serialize session without duplicating `dflash.taps` (after
    /// [`Self::export_taps_preseed_wire_into`]). Defaults to full wire export.
    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.export_session_wire_into(fmt, out)
    }

    /// Restore a previously exported session so generation resumes from a
    /// cached prefix. Returns `true` if applied.
    fn restore_session(&mut self, _snap: &SessionSnapshot) -> bool {
        false
    }

    /// Continue in-place from the runner's current live state when it already
    /// holds the first `live_len` tokens of `prompt` (`0 < live_len < prompt.len()`).
    /// Returns `Ok(Some(logits))` when continued without resetting or
    /// re-restoring, or `Ok(None)` to fall back to snapshot reuse / full prefill.
    fn continue_from_live(
        &mut self,
        _prompt: &[u32],
        _live_len: usize,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Long-context KV context-store occupancy `(blocks, tokens, disk_bytes)`
    /// when a store is enabled (e.g. rlx-qwen3 HNSW memory), else `None`. Lets a
    /// host inspect/track how the store grows without knowing the concrete runner.
    fn kv_store_stats(&self) -> Option<(usize, usize, usize)> {
        None
    }

    /// Whether this runner supports multimodal (image+text) generation.
    fn supports_multimodal(&self) -> bool {
        false
    }

    /// Multimodal generation: prefill with text where image markers are
    /// spliced with vision embeddings derived from `rgb`.
    fn generate_multimodal(
        &mut self,
        _prompt: &str,
        _rgb: &[u8],
        _img_w: usize,
        _img_h: usize,
        _tokenizer: Option<&Path>,
        _n_new: usize,
        _on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        Err(anyhow::anyhow!(
            "this LmRunner does not support multimodal generation"
        ))
    }
}

/// Zero-copy receiver source for pipelined two-stage `RLXQ4SN1` session imports.
pub trait WirePayloadSource: Send {
    fn recv_payload(&mut self) -> std::result::Result<(&[u8], f64), String>;
}

/// Beam search from `first` (the logits after the prompt). Each step every
/// live hypothesis proposes its `2 × beams` likeliest tokens; the best
/// `beams` that do not stop live on, and a stop token among the best
/// `beams` finishes its hypothesis, scored by its log-probability over
/// `length ^ length_penalty`. `step(parents, tokens)` extends the
/// hypotheses: the `i`-th new one is hypothesis `parents[i]` of the last
/// step plus `tokens[i]`, and it returns each one's next logits. Ends with
/// `beams` finished hypotheses or `n_new` tokens; returns the best finished
/// or live one's tokens. Ties go to the earlier hypothesis, then the lower
/// id, so every implementation of `step` picks the same.
///
/// The Hugging Face rule of [`crate::search::BeamConfig::new`]; use
/// [`crate::search::beam_search`] directly for n-best, masks, or other rules.
pub fn beam_search(
    first: &[f32],
    beams: usize,
    n_new: usize,
    stop: &[u32],
    length_penalty: f32,
    mut step: impl FnMut(&[usize], &[u32]) -> anyhow::Result<Vec<Vec<f32>>>,
) -> anyhow::Result<Vec<u32>> {
    let cfg = rlx_search::BeamConfig::new(beams, n_new)
        .stop(stop)
        .length_penalty(length_penalty as f64);
    let best = rlx_search::beam_search(cfg, &[], first, &mut (), |s| step(s.parents, s.tokens))?;
    Ok(best
        .into_iter()
        .next()
        .map(|h| h.tokens)
        .unwrap_or_default())
}

/// A boxed runner is a runner.
///
/// Needed because a server holds `Box<dyn LmRunner>` — the engine is chosen
/// from a string at runtime — while anything generic over `R: LmRunner`,
/// [`HostDriven`] included, needs a concrete type. Without this, the
/// adapters in this module are unreachable from exactly the code that needs
/// them most.
impl LmRunner for Box<dyn LmRunner> {
    fn family(&self) -> &'static str {
        (**self).family()
    }

    fn vocab_size(&self) -> usize {
        (**self).vocab_size()
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        (**self).predict_logits(prompt_ids)
    }

    fn score_continuation(
        &mut self,
        prompt: &[u32],
        continuation: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        (**self).score_continuation(prompt, continuation)
    }

    fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        n_new: usize,
        stop: &[u32],
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        (**self).generate_batch(prompts, n_new, stop)
    }

    fn generate_beam(
        &mut self,
        prompt: &[u32],
        beams: usize,
        n_new: usize,
        stop: &[u32],
        length_penalty: f32,
    ) -> anyhow::Result<Vec<u32>> {
        (**self).generate_beam(prompt, beams, n_new, stop, length_penalty)
    }

    fn prefill_with_media(
        &mut self,
        ids: &[u32],
        media: &[crate::model::Tensor],
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        (**self).prefill_with_media(ids, media)
    }

    fn serve_open(&mut self, slots: usize) -> anyhow::Result<()> {
        (**self).serve_open(slots)
    }

    fn serve_add(&mut self, prompt: &[u32]) -> anyhow::Result<usize> {
        (**self).serve_add(prompt)
    }

    fn serve_step(&mut self) -> anyhow::Result<Vec<(usize, u32)>> {
        (**self).serve_step()
    }

    fn serve_remove(&mut self, slot: usize) {
        (**self).serve_remove(slot)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        (**self).generate(prompt_ids, n_new, on_token)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        (**self).prefill_logits(prompt_ids)
    }

    fn decode_logits(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        (**self).decode_logits(token)
    }

    fn set_multimodal_phase_callback(
        &mut self,
        cb: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,
    ) {
        (**self).set_multimodal_phase_callback(cb);
    }

    fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        snap: &SessionSnapshot,
        reuse_len: usize,
    ) -> anyhow::Result<Vec<f32>> {
        (**self).prefill_logits_reusing(prompt, snap, reuse_len)
    }

    fn export_session(&self) -> Option<SessionSnapshot> {
        (**self).export_session()
    }

    fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        (**self).export_session_into(recycle)
    }

    fn export_session_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        (**self).export_session_wire_into(fmt, out)
    }

    fn export_taps_preseed_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        (**self).export_taps_preseed_wire_into(fmt, out)
    }

    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        (**self).export_session_wire_without_taps_into(fmt, out)
    }

    fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
        (**self).restore_session(snap)
    }

    fn continue_from_live(
        &mut self,
        prompt: &[u32],
        live_len: usize,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        (**self).continue_from_live(prompt, live_len)
    }

    fn kv_store_stats(&self) -> Option<(usize, usize, usize)> {
        (**self).kv_store_stats()
    }

    fn supports_multimodal(&self) -> bool {
        (**self).supports_multimodal()
    }

    fn generate_multimodal(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&Path>,
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        (**self).generate_multimodal(prompt, rgb, img_w, img_h, tokenizer, n_new, on_token)
    }
}

/// A host-driven decode pair for a runner that does not have one.
///
/// `prefill_logits` and `decode_logits` are what a server needs: the caller
/// owns sampling, so temperature, a logit bias, log-probs and stop strings
/// all live above the model. Both default to an error on this trait, which
/// keeps families compiling — and turns a missing override into a runner
/// that cannot generate at all for any caller that samples for itself. That
/// is not hypothetical: `Llama32Runner` had both methods and simply did not
/// forward them through the trait, so every request failed with
/// "unsupported" while the fast path sat there unused.
///
/// This wrapper supplies the pair for any runner by re-prefilling the whole
/// context each step, on top of `predict_logits`, which every runner must
/// implement. It is O(n²) over a generation and no substitute for a
/// family's cached path — it is the difference between slow and broken.
///
/// ```ignore
/// let runner = HostDriven::new(my_runner);   // now `prefill_logits` works
/// ```
pub struct HostDriven<R: LmRunner> {
    inner: R,
    /// The sequence so far. Held here because a trait default cannot own
    /// state, which is the reason the defaults could not be made to work
    /// without a wrapper.
    context: Vec<u32>,
    warned: bool,
}

impl<R: LmRunner> HostDriven<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            context: Vec::new(),
            warned: false,
        }
    }

    /// The runner underneath, for the family's own API.
    pub fn inner(&self) -> &R {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    pub fn into_inner(self) -> R {
        self.inner
    }

    /// Whether the slow path is in use: the family had no cached
    /// host-driven pair and this is re-prefilling the whole context each
    /// token.
    ///
    /// Worth asking, because the cost is quadratic and invisible — a server
    /// that finds this true is serving correct answers at a price it did not
    /// choose, and the fix is in the family's runner rather than here. This
    /// crate does not log, so the answer is returned rather than printed.
    pub fn fell_back(&self) -> bool {
        self.warned
    }

    /// Said once rather than per token, and only where the host has asked
    /// for it: a line per token would bury the output of the thing it is
    /// warning about.
    fn note_fallback(&mut self) {
        if !self.warned {
            self.warned = true;
            if rlx_ir::env::var("RLX_WARN_SLOW_DECODE").is_some() {
                eprintln!(
                    "[lm] {}: no cached host-driven decode; re-prefilling the \
                     whole context each token (O(n^2) over a generation)",
                    self.inner.family()
                );
            }
        }
    }
}

impl<R: LmRunner> LmRunner for HostDriven<R> {
    fn family(&self) -> &'static str {
        self.inner.family()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        self.inner.predict_logits(prompt_ids)
    }

    fn score_continuation(
        &mut self,
        prompt: &[u32],
        continuation: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        self.inner.score_continuation(prompt, continuation)
    }

    fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        n_new: usize,
        stop: &[u32],
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        self.inner.generate_batch(prompts, n_new, stop)
    }

    fn generate_beam(
        &mut self,
        prompt: &[u32],
        beams: usize,
        n_new: usize,
        stop: &[u32],
        length_penalty: f32,
    ) -> anyhow::Result<Vec<u32>> {
        self.inner
            .generate_beam(prompt, beams, n_new, stop, length_penalty)
    }

    fn prefill_with_media(
        &mut self,
        ids: &[u32],
        media: &[crate::model::Tensor],
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        self.inner.prefill_with_media(ids, media)
    }

    fn serve_open(&mut self, slots: usize) -> anyhow::Result<()> {
        self.inner.serve_open(slots)
    }

    fn serve_add(&mut self, prompt: &[u32]) -> anyhow::Result<usize> {
        self.inner.serve_add(prompt)
    }

    fn serve_step(&mut self) -> anyhow::Result<Vec<(usize, u32)>> {
        self.inner.serve_step()
    }

    fn serve_remove(&mut self, slot: usize) {
        self.inner.serve_remove(slot)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        self.inner.generate(prompt_ids, n_new, on_token)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        // The family's own pair if it has one; this wrapper is for when it
        // does not, and wrapping something that does should not make it
        // slower.
        match self.inner.prefill_logits(prompt_ids) {
            Ok(logits) => {
                self.context.clear();
                self.context.extend_from_slice(prompt_ids);
                Ok(logits)
            }
            Err(_) => {
                self.note_fallback();
                self.context.clear();
                self.context.extend_from_slice(prompt_ids);
                self.inner.predict_logits(prompt_ids)
            }
        }
    }

    fn decode_logits(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        if self.context.is_empty() {
            anyhow::bail!(
                "{}: decode_logits before prefill_logits — there is no \
                 sequence to continue",
                self.inner.family()
            );
        }
        if let Ok(logits) = self.inner.decode_logits(token) {
            self.context.push(token);
            return Ok(logits);
        }
        self.note_fallback();
        self.context.push(token);
        let context = std::mem::take(&mut self.context);
        let out = self.inner.predict_logits(&context);
        self.context = context;
        out
    }

    fn set_multimodal_phase_callback(
        &mut self,
        cb: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,
    ) {
        self.inner.set_multimodal_phase_callback(cb);
    }

    fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        snap: &SessionSnapshot,
        reuse_len: usize,
    ) -> anyhow::Result<Vec<f32>> {
        self.inner.prefill_logits_reusing(prompt, snap, reuse_len)
    }

    fn export_session(&self) -> Option<SessionSnapshot> {
        self.inner.export_session()
    }

    fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        self.inner.export_session_into(recycle)
    }

    fn export_session_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.inner.export_session_wire_into(fmt, out)
    }

    fn export_taps_preseed_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.inner.export_taps_preseed_wire_into(fmt, out)
    }

    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.inner.export_session_wire_without_taps_into(fmt, out)
    }

    fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
        self.inner.restore_session(snap)
    }

    fn continue_from_live(
        &mut self,
        prompt: &[u32],
        live_len: usize,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        self.inner.continue_from_live(prompt, live_len)
    }

    fn kv_store_stats(&self) -> Option<(usize, usize, usize)> {
        self.inner.kv_store_stats()
    }

    fn supports_multimodal(&self) -> bool {
        self.inner.supports_multimodal()
    }

    fn generate_multimodal(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&Path>,
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        self.inner
            .generate_multimodal(prompt, rgb, img_w, img_h, tokenizer, n_new, on_token)
    }
}

/// `log softmax(logits)[index]`, accumulated in f64.
pub fn log_softmax_at(logits: &[f32], index: usize) -> anyhow::Result<f32> {
    let x = *logits
        .get(index)
        .ok_or_else(|| anyhow::anyhow!("token {index} outside the {} logits", logits.len()))?;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    Ok((x as f64 - max - sum.ln()) as f32)
}

pub(crate) fn argmax_u32(logits: &[f32]) -> u32 {
    rlx_search::argmax_u32(logits)
}

// ─────────────────────────────────────────────────────────────────
// Weight format + config source
// ─────────────────────────────────────────────────────────────────

/// Weight file format. Detected from the file extension by default;
/// the CLI accepts `--format` to override.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Safetensors,
    Gguf,
    /// MLX / mlx-community layouts (dir, `.safetensors`, `.npz`, `.npy`).
    Mlx,
    /// HuggingFace DDUF (`.dduf` ZIP of nested safetensors).
    Dduf,
}

impl WeightFormat {
    /// Infer format from a path extension (or mlx-community directory).
    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        if path.is_dir() {
            if path.join("config.json").is_file()
                && (path.join("model.safetensors").is_file()
                    || path.join("model.safetensors.index.json").is_file()
                    || std::fs::read_dir(path)?.any(|e| {
                        e.ok()
                            .and_then(|e| e.path().extension().map(|x| x == "safetensors"))
                            .unwrap_or(false)
                    }))
            {
                return Ok(Self::Mlx);
            }
            return Err(anyhow::anyhow!(
                "directory {:?} is not an mlx-community weight dir (need config.json + safetensors)",
                path
            ));
        }
        match path.extension().and_then(|s| s.to_str()) {
            Some("safetensors") => Ok(Self::Safetensors),
            Some("gguf") => Ok(Self::Gguf),
            Some("npz") | Some("npy") => Ok(Self::Mlx),
            Some("dduf") => Ok(Self::Dduf),
            other => Err(anyhow::anyhow!(
                "cannot autodetect weight format from extension {:?} on {:?}",
                other,
                path
            )),
        }
    }

    /// Parse CLI `--format` values (`safetensors` | `gguf` | `mlx` | `dduf`).
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "safetensors" => Ok(Self::Safetensors),
            "gguf" => Ok(Self::Gguf),
            "mlx" | "npz" => Ok(Self::Mlx),
            "dduf" => Ok(Self::Dduf),
            other => Err(anyhow::anyhow!(
                "expected safetensors|gguf|mlx|dduf, got {other}"
            )),
        }
    }
}

/// Where to read a model config from.
///
/// Replaces the per-family `Qwen3ConfigSource`, `Llama32ConfigSource`,
/// `GemmaConfigSource`, `Qwen35ConfigSource` enums.
#[derive(Debug, Clone, Default)]
pub enum ConfigSource<T> {
    /// Read from GGUF metadata.
    #[default]
    Embedded,
    /// Read from a HuggingFace `config.json` at this path.
    JsonFile(PathBuf),
    /// Use the supplied config object directly.
    Explicit(T),
}

// ─────────────────────────────────────────────────────────────────
// Sampling
// ─────────────────────────────────────────────────────────────────

/// Mirostat variant selection. See `crate::samplers::{MirostatV1, MirostatV2}`.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum MirostatMode {
    #[default]
    Off,
    V1,
    V2,
}

/// Sampling parameters. Greedy when `temperature == 0` and no advanced
/// sampler is enabled. All "advanced" knobs default to off / no-op so
/// legacy callers see classic top-k/top-p/temperature behaviour.
///
/// `into_chain()` turns these flat fields into a `SamplerChain` that
/// downstream backends can execute. Ordering follows llama.cpp's
/// canonical chain (penalties → temperature → top-k → typical → top-p
/// → top-n-σ → xtc → mirostat).
#[derive(Debug, Clone)]
pub struct SampleOpts {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub repetition_penalty: f32,

    // ── advanced samplers ────────────────────────────────────────
    /// Dynamic temperature [min, max] gated by softmax entropy.
    /// `None` ⇒ flat temperature only.
    pub dynamic_temp: Option<(f32, f32)>,
    /// Exponent used by [`crate::samplers::DynamicTemperature`].
    pub dynamic_temp_exponent: f32,
    /// Locally-typical sampling (Meister et al. 2022). 1.0 ⇒ off.
    pub typical_p: f32,
    /// Top-n-σ cutoff (Hewitt et al. 2024). 0 ⇒ off.
    pub top_n_sigma: f32,
    /// Min-p cutoff (Nguyen et al. 2024): keep tokens with prob ≥ `min_p` ·
    /// p_max. 0 ⇒ off.
    pub min_p: f32,
    /// XTC: probability of dropping high-confidence top tokens.
    pub xtc_threshold: f32,
    pub xtc_prob: f32,
    /// DRY repetition penalty knobs.
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_max_ngram: usize,
    pub dry_sequence_breakers: Vec<u32>,
    /// Mirostat mode + parameters.
    pub mirostat: MirostatMode,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub mirostat_m: usize,
    /// Frequency / presence penalties (OpenAI-style).
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_window: usize,
    /// Minimum tokens kept by top-p / typical (avoid one-token nucleus).
    pub min_keep: usize,
}

impl Default for SampleOpts {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SampleOpts {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            repetition_penalty: 1.0,
            dynamic_temp: None,
            dynamic_temp_exponent: 1.0,
            typical_p: 1.0,
            top_n_sigma: 0.0,
            min_p: 0.0,
            xtc_threshold: 0.0,
            xtc_prob: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_max_ngram: 32,
            dry_sequence_breakers: Vec::new(),
            mirostat: MirostatMode::Off,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            mirostat_m: 100,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_window: 64,
            min_keep: 1,
        }
    }

    pub fn nucleus(temperature: f32, top_p: f32) -> Self {
        Self {
            temperature,
            top_p,
            ..Self::greedy()
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.mirostat == MirostatMode::Off
    }

    /// True when only classic top-k/top-p/temperature are configured;
    /// backends can take a cheap fast path in this case (e.g. the
    /// existing `sample_row` CPU kernel) instead of building a chain.
    pub fn is_classic(&self) -> bool {
        self.dynamic_temp.is_none()
            && self.typical_p >= 1.0
            && self.top_n_sigma <= 0.0
            && self.min_p <= 0.0
            && self.xtc_prob <= 0.0
            && self.dry_multiplier <= 0.0
            && self.mirostat == MirostatMode::Off
            && self.frequency_penalty == 0.0
            && self.presence_penalty == 0.0
            && (self.repetition_penalty - 1.0).abs() < f32::EPSILON
    }

    /// Build the `SamplerChain` corresponding to these options. The
    /// returned chain is ready to drive `SamplerChain::sample` against
    /// a logits row + history. Greedy decoding produces a chain with
    /// one `Temperature{t:1e-6}` step (which collapses to argmax after
    /// softmax) — callers that want true greedy can short-circuit via
    /// `is_greedy()` before building the chain.
    pub fn into_chain(&self) -> crate::samplers::SamplerChain {
        use crate::samplers::*;
        let mut b = SamplerChain::builder();

        // 1. Penalties operate on raw logits, before any temperature
        //    scaling — matches llama.cpp's order.
        if (self.repetition_penalty - 1.0).abs() > f32::EPSILON
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
        {
            b = b.push(RepetitionPenalty {
                penalty: self.repetition_penalty,
                frequency: self.frequency_penalty,
                presence: self.presence_penalty,
                last_n: self.repetition_window,
            });
        }
        if self.dry_multiplier > 0.0 {
            b = b.push(Dry {
                multiplier: self.dry_multiplier,
                base: self.dry_base,
                allowed_length: self.dry_allowed_length,
                max_ngram: self.dry_max_ngram,
                sequence_breakers: self.dry_sequence_breakers.clone(),
            });
        }

        // 2. Temperature (dynamic or static). Mirostat replaces both.
        if self.mirostat == MirostatMode::Off {
            if let Some((mn, mx)) = self.dynamic_temp {
                b = b.push(DynamicTemperature {
                    min: mn,
                    max: mx,
                    exponent: self.dynamic_temp_exponent,
                });
            } else if self.temperature > 0.0 && (self.temperature - 1.0).abs() > f32::EPSILON {
                b = b.push(Temperature {
                    t: self.temperature,
                });
            } else if self.temperature <= 0.0 {
                b = b.push(Temperature { t: 1e-6 });
            }
        }

        // 3. Filters: top-k → typical → top-p → top-n-sigma → xtc.
        if let Some(k) = self.top_k {
            if k > 0 {
                b = b.push(TopK { k: k as usize });
            }
        }
        if self.typical_p < 1.0 && self.typical_p > 0.0 {
            b = b.push(TypicalP {
                p: self.typical_p,
                min_keep: self.min_keep,
            });
        }
        if self.top_p < 1.0 && self.top_p > 0.0 {
            b = b.push(TopP {
                p: self.top_p,
                min_keep: self.min_keep,
            });
        }
        if self.min_p > 0.0 {
            b = b.push(MinP {
                p: self.min_p,
                min_keep: self.min_keep,
            });
        }
        if self.top_n_sigma > 0.0 {
            b = b.push(TopNSigma {
                n: self.top_n_sigma,
            });
        }
        if self.xtc_prob > 0.0 && self.xtc_threshold > 0.0 {
            b = b.push(Xtc {
                threshold: self.xtc_threshold,
                prob: self.xtc_prob,
                min_keep: self.min_keep,
            });
        }

        // 4. Mirostat (replaces softmax+sample at the end of the chain).
        match self.mirostat {
            MirostatMode::Off => {}
            MirostatMode::V1 => {
                b = b.push(MirostatV1 {
                    tau: self.mirostat_tau,
                    eta: self.mirostat_eta,
                    m: self.mirostat_m,
                });
            }
            MirostatMode::V2 => {
                b = b.push(MirostatV2 {
                    tau: self.mirostat_tau,
                    eta: self.mirostat_eta,
                });
            }
        }
        b.build()
    }
}

// ─────────────────────────────────────────────────────────────────
// Shared builder
// ─────────────────────────────────────────────────────────────────

/// Auto-packed threshold: prefer K-quant packed loading for GGUF
/// files >= this size. Cuts host memory ~6× on Q4_K_M models.
pub const PACKED_GGUF_AUTO_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;

/// Builder fields common to every per-family runner.
///
/// Per-family runner builders should wrap this and forward the
/// methods (or use `#[rlx_runner]` from `rlx-macros`).
#[derive(Debug, Clone)]
pub struct LmRunnerBuilder<Cfg> {
    pub weights: Option<PathBuf>,
    pub config: ConfigSource<Cfg>,
    pub device: Device,
    pub max_seq: usize,
    pub max_memory_gb: Option<f32>,
    pub stream: bool,
    pub sample: SampleOpts,
    pub format: Option<WeightFormat>,
    /// `None` = auto-detect (packed when GGUF ≥ 256 MB).
    pub packed_weights: Option<bool>,
    /// Substring for picking one GGUF in a directory (default `Q4_K_M`).
    pub prefer_gguf: Option<String>,
}

impl<Cfg> Default for LmRunnerBuilder<Cfg> {
    fn default() -> Self {
        Self {
            weights: None,
            config: ConfigSource::Embedded,
            device: Device::Cpu,
            max_seq: 128,
            max_memory_gb: None,
            stream: true,
            sample: SampleOpts::greedy(),
            format: None,
            packed_weights: None,
            prefer_gguf: None,
        }
    }
}

impl<Cfg> LmRunnerBuilder<Cfg> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn weights<P: Into<PathBuf>>(mut self, p: P) -> Self {
        self.weights = Some(p.into());
        self
    }

    pub fn config(mut self, src: ConfigSource<Cfg>) -> Self {
        self.config = src;
        self
    }

    pub fn config_value(self, cfg: Cfg) -> Self {
        self.config(ConfigSource::Explicit(cfg))
    }

    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }

    pub fn max_seq(mut self, n: usize) -> Self {
        self.max_seq = n;
        self
    }

    pub fn max_memory_gb(mut self, gb: f32) -> Self {
        self.max_memory_gb = Some(gb);
        self
    }

    pub fn stream(mut self, on: bool) -> Self {
        self.stream = on;
        self
    }

    pub fn sample(mut self, s: SampleOpts) -> Self {
        self.sample = s;
        self
    }

    pub fn format(mut self, fmt: WeightFormat) -> Self {
        self.format = Some(fmt);
        self
    }

    pub fn packed_weights(mut self, on: bool) -> Self {
        self.packed_weights = Some(on);
        self
    }

    pub fn prefer_gguf<S: Into<String>>(mut self, q: S) -> Self {
        self.prefer_gguf = Some(q.into());
        self
    }

    /// Resolve the format using the explicit override or the file extension.
    pub fn resolved_format(&self) -> anyhow::Result<WeightFormat> {
        match self.format {
            Some(f) => Ok(f),
            None => {
                let p = self
                    .weights
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("weights path required"))?;
                WeightFormat::from_path(p)
            }
        }
    }

    /// Determine whether packed GGUF loading should be used. Honors an
    /// explicit override; otherwise auto-enables for GGUF files at or
    /// above [`PACKED_GGUF_AUTO_THRESHOLD_BYTES`].
    pub fn resolved_packed(&self, fmt: WeightFormat) -> bool {
        match self.packed_weights {
            Some(b) => b,
            None => {
                if !matches!(fmt, WeightFormat::Gguf) {
                    return false;
                }
                self.weights
                    .as_deref()
                    .and_then(|p| std::fs::metadata(p).ok())
                    .map(|m| m.len() >= PACKED_GGUF_AUTO_THRESHOLD_BYTES)
                    .unwrap_or(false)
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Model registry (auto-dispatch by path)
// ─────────────────────────────────────────────────────────────────

/// Family-routing entry: a short name + a probe closure that returns
/// `true` for files this family should handle.
///
/// Registered at process start by `register_model` (or by a
/// `#[rlx_runner]`-generated `inventory` entry). [`auto_runner_name`]
/// walks the registry and returns the first matching family.
pub struct ModelRegistration {
    pub family: &'static str,
    pub description: &'static str,
    /// `(arch_str_lower_case, path) -> bool`. `arch_str_lower_case` is
    /// the GGUF `general.architecture` (`""` for safetensors); `path`
    /// is the concrete weights file. Implementations should return
    /// `true` if the family owns this file.
    pub matches: fn(arch: &str, path: &Path) -> bool,
}

inventory::collect!(ModelRegistration);

/// Re-export of `inventory` so the `register_lm_runner!` proc-macro
/// can call `::rlx_runtime::lm::inventory::submit!` without forcing
/// every caller to add `inventory` to their Cargo.toml.
pub extern crate inventory;

/// Iterate over every registered family.
pub fn registered_models() -> impl Iterator<Item = &'static ModelRegistration> {
    inventory::iter::<ModelRegistration>.into_iter()
}

/// Find the family that claims `(arch, path)`.
pub fn auto_runner_name(arch: &str, path: &Path) -> Option<&'static str> {
    let arch_lc = arch.to_ascii_lowercase();
    registered_models()
        .find(|m| (m.matches)(&arch_lc, path))
        .map(|m| m.family)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Greedy takes the likelier first token into a flat continuation; two
    /// beams find the pair that is likelier as a whole.
    #[test]
    fn beam_search_finds_the_likelier_sequence() {
        let ln = |p: &[f32]| p.iter().map(|v| v.ln()).collect::<Vec<f32>>();
        // Tokens 0 and 1, 2 stops. After 0 nothing is likely; after 1, 0 is.
        let first = ln(&[0.6, 0.4, 1e-6]);
        let after = |t: u32| {
            if t == 0 {
                ln(&[0.34, 0.33, 0.33])
            } else {
                ln(&[0.95, 0.04, 0.01])
            }
        };
        let run = |beams: usize| {
            let mut hyps: Vec<Vec<u32>> = vec![vec![]];
            beam_search(&first, beams, 2, &[2], 1.0, |parents, tokens| {
                hyps = parents
                    .iter()
                    .zip(tokens)
                    .map(|(&p, &t)| {
                        let mut h = hyps[p].clone();
                        h.push(t);
                        h
                    })
                    .collect();
                Ok(hyps.iter().map(|h| after(*h.last().unwrap())).collect())
            })
            .unwrap()
        };
        assert_eq!(run(1), vec![0, 0], "one beam is greedy");
        assert_eq!(run(2), vec![1, 0]);
    }

    #[test]
    fn config_source_default_is_embedded() {
        let s: ConfigSource<()> = ConfigSource::default();
        assert!(matches!(s, ConfigSource::Embedded));
    }

    #[test]
    fn builder_defaults_match_legacy_runners() {
        let b: LmRunnerBuilder<()> = LmRunnerBuilder::new();
        assert_eq!(b.device, Device::Cpu);
        assert_eq!(b.max_seq, 128);
        assert!(b.stream);
        assert!(b.sample.is_greedy());
        assert!(b.packed_weights.is_none());
    }

    #[test]
    fn packed_auto_size_threshold() {
        let mut b: LmRunnerBuilder<()> = LmRunnerBuilder::new();
        b.weights = Some("/nonexistent/file.gguf".into());
        // Missing file → auto returns false (no metadata).
        assert!(!b.resolved_packed(WeightFormat::Gguf));
        // Explicit override wins.
        b.packed_weights = Some(true);
        assert!(b.resolved_packed(WeightFormat::Gguf));
        // Non-GGUF never auto-packs.
        b.packed_weights = None;
        assert!(!b.resolved_packed(WeightFormat::Safetensors));
    }
}

#[cfg(test)]
mod host_driven_tests {
    use super::*;

    /// A runner with no host-driven pair, standing in for a family that has
    /// not wired one up. Its logits are a deterministic function of the
    /// context, so greedy decoding from the same prompt must give the same
    /// tokens however it is driven.
    struct NoPair {
        vocab: usize,
        prefills: usize,
    }

    impl LmRunner for NoPair {
        fn family(&self) -> &'static str {
            "nopair"
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            self.prefills += 1;
            // Peaks at (sum of context + len) % vocab, so the argmax moves
            // with the context rather than being constant.
            let pick = (prompt_ids.iter().map(|&t| t as usize).sum::<usize>() + prompt_ids.len())
                % self.vocab;
            let mut l = vec![0.0f32; self.vocab];
            l[pick] = 1.0;
            Ok(l)
        }
    }

    /// A runner that *does* have the pair, to check the wrapper gets out of
    /// the way rather than adding its slow path on top.
    struct HasPair {
        vocab: usize,
        context: Vec<u32>,
        prefills: usize,
    }

    impl LmRunner for HasPair {
        fn family(&self) -> &'static str {
            "haspair"
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            self.prefills += 1;
            let pick = (prompt_ids.iter().map(|&t| t as usize).sum::<usize>() + prompt_ids.len())
                % self.vocab;
            let mut l = vec![0.0f32; self.vocab];
            l[pick] = 1.0;
            Ok(l)
        }
        fn prefill_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            self.context = prompt_ids.to_vec();
            self.predict_logits(prompt_ids)
        }
        fn decode_logits(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
            self.context.push(token);
            let c = std::mem::take(&mut self.context);
            let out = self.predict_logits(&c);
            self.context = c;
            out
        }
    }

    fn host_driven_tokens<R: LmRunner>(r: &mut R, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut logits = LmRunner::prefill_logits(r, prompt).expect("prefill");
        let mut out = Vec::new();
        for _ in 0..n {
            let t = argmax_u32(&logits);
            out.push(t);
            logits = LmRunner::decode_logits(r, t).expect("decode");
        }
        out
    }

    #[test]
    fn a_runner_without_the_pair_cannot_be_driven_by_a_server() {
        // The state of affairs this wrapper exists for, pinned so the error
        // keeps saying what to do about it.
        let mut bare = NoPair {
            vocab: 16,
            prefills: 0,
        };
        let err = LmRunner::prefill_logits(&mut bare, &[1, 2])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported"), "{err}");
        assert!(
            err.contains("HostDriven"),
            "the error should name the fix: {err}"
        );
    }

    #[test]
    fn wrapping_it_gives_the_same_tokens_as_its_own_generate() {
        // The cross-check that matters: the host-driven loop and the
        // runner's own greedy loop are two ways of doing one thing, and a
        // wrapper that quietly dropped or double-counted a token would
        // still look plausible. Same prompt, same decoding, same tokens.
        let prompt = [3u32, 5, 7];
        let mut own = NoPair {
            vocab: 16,
            prefills: 0,
        };
        let want = own
            .generate(&prompt, 6, &mut |_| true)
            .expect("the default greedy loop");

        let mut wrapped = HostDriven::new(NoPair {
            vocab: 16,
            prefills: 0,
        });
        let got = host_driven_tokens(&mut wrapped, &prompt, 6);
        assert_eq!(got, want);
        assert!(
            wrapped.fell_back(),
            "NoPair has no cached pair, so this is the slow path"
        );
    }

    #[test]
    fn wrapping_a_runner_that_has_the_pair_uses_it() {
        // The wrapper must not impose its fallback on a family that already
        // has a fast path — the cost of being wrapped should be nothing.
        let mut wrapped = HostDriven::new(HasPair {
            vocab: 16,
            context: Vec::new(),
            prefills: 0,
        });
        let got = host_driven_tokens(&mut wrapped, &[3, 5, 7], 6);
        assert_eq!(got.len(), 6);
        assert!(
            !wrapped.fell_back(),
            "the family's own pair should have been used"
        );
    }

    #[test]
    fn decoding_before_prefilling_says_so() {
        // Rather than returning logits for an empty context, which reads as
        // a working model answering nonsense.
        let mut wrapped = HostDriven::new(NoPair {
            vocab: 16,
            prefills: 0,
        });
        let err = LmRunner::decode_logits(&mut wrapped, 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("before prefill"), "{err}");
    }

    #[test]
    fn the_context_grows_by_exactly_one_token_per_step() {
        // The failure this guards is an off-by-one in the fallback: a
        // context that misses a token still decodes, and the only symptom
        // is a worse answer.
        let mut wrapped = HostDriven::new(NoPair {
            vocab: 1024,
            prefills: 0,
        });
        let prompt = [2u32, 4];
        let mut logits = LmRunner::prefill_logits(&mut wrapped, &prompt).unwrap();
        let mut expect: Vec<u32> = prompt.to_vec();
        for _ in 0..5 {
            let t = argmax_u32(&logits);
            expect.push(t);
            logits = LmRunner::decode_logits(&mut wrapped, t).unwrap();
            // The stand-in's argmax is a function of the whole context, so
            // reproducing it independently proves the wrapper fed the same
            // context.
            let want = (expect.iter().map(|&t| t as usize).sum::<usize>() + expect.len()) % 1024;
            assert_eq!(argmax_u32(&logits) as usize, want, "context: {expect:?}");
        }
    }
}

#[cfg(test)]
mod snapshot_wire_tests {
    use super::*;
    use crate::kv_cache::LayerKvCache;

    fn assert_f32_bits_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "f32 bit mismatch at {i}");
        }
    }

    #[test]
    fn roundtrip_bit_exact_with_extra_and_unaligned_decode() {
        let kv = LayerKvCache {
            past_len: 3,
            layers_k: vec![
                vec![1.0f32, -2.5, f32::from_bits(0x8000_0000), 6.25],
                vec![0.25f32, -0.75],
            ],
            layers_v: vec![
                vec![-1.0f32, 2.5, 42.0, f32::from_bits(0x7fc0_1234)],
                vec![9.5f32, -8.25],
            ],
            layers_kv_base: vec![0, 1],
        };
        let extra = SessionExtraState {
            tensors: vec![
                ("gdn.scan".into(), vec![1.25f32, -3.5, 7.75]),
                ("ple.conv".into(), vec![]),
            ],
            u32_vecs: vec![("ngram.hist".into(), vec![101, 202, 303, 404])],
            scalars: vec![("position".into(), 3), ("ring_head".into(), 99)],
            last_logits: Some(vec![0.1f32, 0.9, -4.2, 12.34]),
        };
        let snap = SessionSnapshot::with_extra(kv, vec![248045, 8678, 17], extra);
        let wire = snap.to_wire_bytes();
        assert_eq!(&wire[..8], b"RLXQ4SN1");

        // Decode both aligned and deliberately 1-byte misaligned slices.
        for skew in 0..4usize {
            let mut buf = vec![0xAAu8; skew];
            buf.extend_from_slice(&wire);
            let decoded = SessionSnapshot::from_wire_bytes(&buf[skew..]).expect("decode");
            assert_eq!(decoded.kv.past_len, snap.kv.past_len);
            assert_eq!(decoded.kv.layers_kv_base, snap.kv.layers_kv_base);
            assert_eq!(decoded.tokens, snap.tokens);
            assert_eq!(decoded.kv.layers_k.len(), snap.kv.layers_k.len());
            for i in 0..snap.kv.layers_k.len() {
                assert_f32_bits_eq(&decoded.kv.layers_k[i], &snap.kv.layers_k[i]);
                assert_f32_bits_eq(&decoded.kv.layers_v[i], &snap.kv.layers_v[i]);
            }
            let dex = decoded.extra.as_ref().expect("extra");
            let oex = snap.extra.as_ref().expect("extra");
            assert_eq!(dex.tensors.len(), oex.tensors.len());
            for (d, o) in dex.tensors.iter().zip(oex.tensors.iter()) {
                assert_eq!(d.0, o.0);
                assert_f32_bits_eq(&d.1, &o.1);
            }
            assert_eq!(dex.u32_vecs, oex.u32_vecs);
            assert_eq!(dex.scalars, oex.scalars);
            assert_f32_bits_eq(
                dex.last_logits.as_ref().unwrap(),
                oex.last_logits.as_ref().unwrap(),
            );
        }
    }

    #[test]
    fn roundtrip_without_extra_and_rejects_bad_frames() {
        let kv = LayerKvCache {
            past_len: 0,
            layers_k: vec![vec![]],
            layers_v: vec![vec![]],
            layers_kv_base: vec![0],
        };
        let snap = SessionSnapshot::new(kv, vec![]);
        let wire = snap.to_wire_bytes();
        let decoded = SessionSnapshot::from_wire_bytes(&wire).expect("decode empty");
        assert_eq!(decoded.kv.past_len, 0);
        assert!(decoded.tokens.is_empty());
        assert!(decoded.extra.is_none());

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert!(SessionSnapshot::from_wire_bytes(&bad_magic).is_err());

        assert!(SessionSnapshot::from_wire_bytes(&wire[..wire.len() - 1]).is_err());

        let mut trailing = wire;
        trailing.push(0);
        assert!(SessionSnapshot::from_wire_bytes(&trailing).is_err());
    }

    #[test]
    fn roundtrip_compressed_bf16_and_q8_formats() {
        let mut k0 = Vec::with_capacity(140);
        let mut v0 = Vec::with_capacity(140);
        for i in 0..140 {
            let x = ((i as f32) - 70.0) * 0.125;
            k0.push(x);
            v0.push(-x * 0.5);
        }
        let kv = LayerKvCache {
            past_len: 3,
            layers_k: vec![k0.clone(), vec![0.0; 5]],
            layers_v: vec![v0.clone(), vec![]],
            layers_kv_base: vec![0, 140],
        };
        let extra = SessionExtraState {
            tensors: vec![
                ("gdn.scan".into(), (0..96).map(|i| (i as f32 - 48.0) * 0.25).collect()),
                ("ple.conv".into(), vec![]),
            ],
            u32_vecs: vec![("ngram.hist".into(), vec![101, 202, 303])],
            scalars: vec![("position".into(), 3)],
            last_logits: Some(vec![0.125f32, -0.5, 9.75]),
        };
        let snap = SessionSnapshot::with_extra(kv, vec![10, 20, 30], extra);
        let f32_wire = snap.to_wire_bytes_with_format(SnapshotWireFormat::F32);
        assert_eq!(f32_wire, snap.to_wire_bytes());

        let bf16_wire = snap.to_wire_bytes_with_format(SnapshotWireFormat::Bf16);
        assert!(bf16_wire.len() < f32_wire.len());
        let dec_bf16 = SessionSnapshot::from_wire_bytes(&bf16_wire).expect("decode bf16");
        assert_eq!(dec_bf16.tokens, snap.tokens);
        assert_eq!(dec_bf16.kv.past_len, snap.kv.past_len);
        for (a, b) in dec_bf16.kv.layers_k[0].iter().zip(k0.iter()) {
            assert!((a - b).abs() <= b.abs() * 0.01 + 1e-3, "bf16 err: {a} vs {b}");
        }
        assert_f32_bits_eq(
            dec_bf16.extra.as_ref().unwrap().last_logits.as_ref().unwrap(),
            snap.extra.as_ref().unwrap().last_logits.as_ref().unwrap(),
        );

        let q8_wire = snap.to_wire_bytes_with_format(SnapshotWireFormat::Q8);
        assert!(q8_wire.len() < bf16_wire.len());
        let dec_q8 = SessionSnapshot::from_wire_bytes(&q8_wire).expect("decode q8");
        assert_eq!(dec_q8.tokens, snap.tokens);
        for (a, b) in dec_q8.kv.layers_k[0].iter().zip(k0.iter()) {
            assert!((a - b).abs() <= 0.1, "q8 err: {a} vs {b}");
        }
        assert!(dec_q8.kv.layers_v[1].is_empty());

        let mut bad_flags = bf16_wire.clone();
        bad_flags[12..16].copy_from_slice(&(0x1u32 | 0x2 | 0x4).to_le_bytes());
        assert!(SessionSnapshot::from_wire_bytes(&bad_flags).is_err());

        let mut unknown_flags = bf16_wire.clone();
        unknown_flags[12..16].copy_from_slice(&0x10u32.to_le_bytes());
        assert!(SessionSnapshot::from_wire_bytes(&unknown_flags).is_err());

        let mut hybrid_conflict = bf16_wire;
        hybrid_conflict[12..16].copy_from_slice(&(0x2u32 | 0x8u32).to_le_bytes());
        assert!(SessionSnapshot::from_wire_bytes(&hybrid_conflict).is_err());

        let hybrid_snap = SessionSnapshot::with_extra(
            LayerKvCache {
                past_len: 3,
                layers_k: vec![k0.clone()],
                layers_v: vec![v0.clone()],
                layers_kv_base: vec![0],
            },
            vec![10, 20, 30],
            SessionExtraState {
                tensors: vec![
                    ("gdn.0.scan".into(), (0..96).map(|i| (i as f32 - 48.0) * 0.25).collect()),
                    ("dflash.kv.0".into(), (0..128).map(|i| (i as f32 - 64.0) * 0.05).collect()),
                ],
                u32_vecs: vec![],
                scalars: vec![("consumed".into(), 3)],
                last_logits: Some(vec![0.125f32, -0.5, 9.75]),
            },
        );
        let hybrid_wire = hybrid_snap.to_wire_bytes_with_format(SnapshotWireFormat::Hybrid);
        let dec_hybrid = SessionSnapshot::from_wire_bytes(&hybrid_wire).expect("decode hybrid");
        assert_eq!(dec_hybrid.tokens, hybrid_snap.tokens);
        for (a, b) in dec_hybrid.kv.layers_k[0].iter().zip(k0.iter()) {
            assert!((a - b).abs() <= 0.1, "hybrid q8 kv err: {a} vs {b}");
        }
        for (a, b) in dec_hybrid.extra.as_ref().unwrap().tensors[0]
            .1
            .iter()
            .zip(hybrid_snap.extra.as_ref().unwrap().tensors[0].1.iter())
        {
            assert!((a - b).abs() <= b.abs() * 0.01 + 1e-3, "hybrid bf16 gdn err: {a} vs {b}");
        }

        // Verify multi-threaded encode/decode path (> 65536 floats).
        let big_k: Vec<f32> = (0..40_000).map(|i| ((i % 251) as f32 - 125.0) * 0.03).collect();
        let big_v: Vec<f32> = (0..40_000).map(|i| ((i % 199) as f32 - 99.0) * 0.04).collect();
        let big_snap = SessionSnapshot::with_extra(
            LayerKvCache {
                past_len: 100,
                layers_k: vec![big_k.clone(), big_k.clone()],
                layers_v: vec![big_v.clone(), big_v.clone()],
                layers_kv_base: vec![0, 0],
            },
            vec![1; 100],
            SessionExtraState {
                tensors: vec![
                    ("gdn.0.scan".into(), vec![0.5; 20_000]),
                    ("dflash.kv.0".into(), vec![-0.25; 20_000]),
                ],
                u32_vecs: vec![],
                scalars: vec![],
                last_logits: None,
            },
        );
        for fmt in [
            SnapshotWireFormat::F32,
            SnapshotWireFormat::Bf16,
            SnapshotWireFormat::Q8,
            SnapshotWireFormat::Hybrid,
        ] {
            let w = big_snap.to_wire_bytes_with_format(fmt);
            let dec = SessionSnapshot::from_wire_bytes(&w).expect("parallel big decode");
            assert_eq!(dec.kv.layers_k.len(), 2);
            assert_eq!(dec.kv.layers_k[0].len(), 40_000);
            assert_eq!(dec.extra.as_ref().unwrap().tensors[0].1.len(), 20_000);
            if fmt == SnapshotWireFormat::F32 {
                assert_f32_bits_eq(&dec.kv.layers_k[0], &big_k);
                assert_f32_bits_eq(&dec.kv.layers_v[1], &big_v);
            }
        }

        assert_eq!(SnapshotWireFormat::parse_str("f32").unwrap(), SnapshotWireFormat::F32);
        assert_eq!(SnapshotWireFormat::parse_str("BF16").unwrap(), SnapshotWireFormat::Bf16);
        assert_eq!(SnapshotWireFormat::parse_str("q8").unwrap(), SnapshotWireFormat::Q8);
        assert_eq!(SnapshotWireFormat::parse_str("hybrid").unwrap(), SnapshotWireFormat::Hybrid);
        assert!(SnapshotWireFormat::parse_str("int4").is_err());
    }

    fn make_synthetic_snapshot(n_layers: usize, kv_elems: usize, extra_elems: usize) -> SessionSnapshot {
        let mut layers_k = Vec::with_capacity(n_layers);
        let mut layers_v = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let k: Vec<f32> = (0..kv_elems)
                .map(|i| (((i + li * 13) % 257) as f32 - 128.0) * 0.03125)
                .collect();
            let v: Vec<f32> = (0..kv_elems)
                .map(|i| (((i + li * 29) % 239) as f32 - 119.0) * 0.025)
                .collect();
            layers_k.push(k);
            layers_v.push(v);
        }
        let extra_tensors = if extra_elems > 0 {
            vec![
                (
                    "gdn.0.scan".into(),
                    (0..extra_elems)
                        .map(|i| ((i % 193) as f32 - 96.0) * 0.0625)
                        .collect(),
                ),
                (
                    "dflash.kv.0".into(),
                    (0..extra_elems)
                        .map(|i| ((i % 181) as f32 - 90.0) * 0.05)
                        .collect(),
                ),
            ]
        } else {
            vec![]
        };
        let extra = SessionExtraState {
            tensors: extra_tensors,
            u32_vecs: vec![("ngram.hist".into(), vec![10, 20, 30, 40])],
            scalars: vec![("position".into(), 1234)],
            last_logits: Some(vec![0.1f32, -0.5, 9.75, 2.25]),
        };
        SessionSnapshot::with_extra(
            LayerKvCache {
                past_len: 1234,
                layers_k,
                layers_v,
                layers_kv_base: vec![0; n_layers],
            },
            vec![7; 64],
            extra,
        )
    }

    #[test]
    fn to_wire_bytes_with_format_into_matches_and_keeps_high_water() {
        let small = make_synthetic_snapshot(2, 128, 64);
        let big = make_synthetic_snapshot(2, 40_000, 20_000);
        let mut buf = Vec::new();
        let mut high_water_cap = 0usize;
        let mut high_water_len = 0usize;

        for fmt in [
            SnapshotWireFormat::F32,
            SnapshotWireFormat::Bf16,
            SnapshotWireFormat::Q8,
            SnapshotWireFormat::Hybrid,
        ] {
            for snap in [&small, &big, &small] {
                let expected = snap.to_wire_bytes_with_format(fmt);
                let n = snap.to_wire_bytes_with_format_into(fmt, &mut buf);
                assert_eq!(n, expected.len());
                assert_eq!(&buf[..n], expected.as_slice());
                assert!(
                    buf.capacity() >= high_water_cap,
                    "buffer capacity dropped: {} < {}",
                    buf.capacity(),
                    high_water_cap
                );
                assert!(
                    buf.len() >= high_water_len,
                    "buffer len dropped: {} < {}",
                    buf.len(),
                    high_water_len
                );
                high_water_cap = buf.capacity();
                high_water_len = buf.len();
            }
        }
        // Shrinking back to `small` must leave the high-water buffer intact and un-reallocated.
        let ptr_before = buf.as_ptr();
        let cap_before = buf.capacity();
        let n_small = small.to_wire_bytes_with_format_into(SnapshotWireFormat::F32, &mut buf);
        assert_eq!(buf.as_ptr(), ptr_before);
        assert_eq!(buf.capacity(), cap_before);
        assert_eq!(n_small, small.to_wire_bytes_with_format(SnapshotWireFormat::F32).len());
        assert_eq!(
            &buf[..n_small],
            small.to_wire_bytes_with_format(SnapshotWireFormat::F32).as_slice()
        );
    }

    #[test]
    fn from_wire_bytes_into_reuses_buffers_and_matches_exact_tensors() {
        // Test both single-threaded and multi-threaded (> 65_536 floats) paths.
        for snap in [
            make_synthetic_snapshot(2, 128, 64),
            make_synthetic_snapshot(2, 40_000, 20_000),
        ] {
            let wire = snap.to_wire_bytes_with_format(SnapshotWireFormat::F32);
            let mut recycle: Vec<Vec<f32>> = Vec::new();
            let first =
                SessionSnapshot::from_wire_bytes_into(&wire, &mut recycle).expect("first decode");
            assert_eq!(first.kv.past_len, snap.kv.past_len);
            assert_eq!(first.tokens, snap.tokens);
            for i in 0..snap.kv.layers_k.len() {
                assert_f32_bits_eq(&first.kv.layers_k[i], &snap.kv.layers_k[i]);
                assert_f32_bits_eq(&first.kv.layers_v[i], &snap.kv.layers_v[i]);
            }
            for (d, o) in first
                .extra
                .as_ref()
                .unwrap()
                .tensors
                .iter()
                .zip(snap.extra.as_ref().unwrap().tensors.iter())
            {
                assert_eq!(d.0, o.0);
                assert_f32_bits_eq(&d.1, &o.1);
            }

            let mut expected_ptrs: Vec<*const f32> = Vec::new();
            for v in &first.kv.layers_k {
                expected_ptrs.push(v.as_ptr());
            }
            for v in &first.kv.layers_v {
                expected_ptrs.push(v.as_ptr());
            }
            for (_, v) in &first.extra.as_ref().unwrap().tensors {
                expected_ptrs.push(v.as_ptr());
            }
            if let Some(ref logits) = first.extra.as_ref().unwrap().last_logits {
                expected_ptrs.push(logits.as_ptr());
            }
            expected_ptrs.sort();

            first.recycle_buffers_into(&mut recycle);
            assert_eq!(recycle.len(), expected_ptrs.len());

            let second =
                SessionSnapshot::from_wire_bytes_into(&wire, &mut recycle).expect("second decode");
            assert!(
                recycle.is_empty(),
                "expected all recycled buffers to be reused, {} left",
                recycle.len()
            );
            let mut actual_ptrs: Vec<*const f32> = Vec::new();
            for v in &second.kv.layers_k {
                actual_ptrs.push(v.as_ptr());
            }
            for v in &second.kv.layers_v {
                actual_ptrs.push(v.as_ptr());
            }
            for (_, v) in &second.extra.as_ref().unwrap().tensors {
                actual_ptrs.push(v.as_ptr());
            }
            if let Some(ref logits) = second.extra.as_ref().unwrap().last_logits {
                actual_ptrs.push(logits.as_ptr());
            }
            actual_ptrs.sort();
            assert_eq!(
                actual_ptrs, expected_ptrs,
                "expected zero new allocations when decoding into recycled buffers"
            );

            for i in 0..snap.kv.layers_k.len() {
                assert_f32_bits_eq(&second.kv.layers_k[i], &snap.kv.layers_k[i]);
                assert_f32_bits_eq(&second.kv.layers_v[i], &snap.kv.layers_v[i]);
            }
            let dex = second.extra.as_ref().unwrap();
            let oex = snap.extra.as_ref().unwrap();
            assert_eq!(dex.u32_vecs, oex.u32_vecs);
            assert_eq!(dex.scalars, oex.scalars);
            assert_f32_bits_eq(dex.last_logits.as_ref().unwrap(), oex.last_logits.as_ref().unwrap());
        }
    }

    #[test]
    #[ignore = "timing microbenchmark; run with -- --ignored --nocapture"]
    fn wire_reuse_microbench_30mib() {
        // 8 layers * 2 (K,V) * 491_520 floats * 4 bytes = 30.0 MiB (+ tiny extra).
        let snap = make_synthetic_snapshot(8, 491_520, 0);
        let wire_len_mib = snap.byte_len() as f64 / (1024.0 * 1024.0);
        let iters = 10usize;

        // Fresh alloc encode/decode (warm floor = min across iters).
        let mut fresh_enc_ms = Vec::with_capacity(iters);
        let mut fresh_dec_ms = Vec::with_capacity(iters);
        let mut ref_wire = Vec::new();
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let w = snap.to_wire_bytes_with_format(SnapshotWireFormat::F32);
            fresh_enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = std::time::Instant::now();
            let d = SessionSnapshot::from_wire_bytes(&w).expect("fresh decode");
            fresh_dec_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&d);
            ref_wire = w;
        }

        // Pre-warmed reuse encode/decode.
        let mut wire_buf = Vec::new();
        let mut recycle: Vec<Vec<f32>> = Vec::new();
        let n = snap.to_wire_bytes_with_format_into(SnapshotWireFormat::F32, &mut wire_buf);
        let warm = SessionSnapshot::from_wire_bytes_into(&wire_buf[..n], &mut recycle)
            .expect("warm decode");
        warm.recycle_buffers_into(&mut recycle);

        let mut reuse_enc_ms = Vec::with_capacity(iters);
        let mut reuse_dec_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let n = snap.to_wire_bytes_with_format_into(SnapshotWireFormat::F32, &mut wire_buf);
            reuse_enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = std::time::Instant::now();
            let d = SessionSnapshot::from_wire_bytes_into(&wire_buf[..n], &mut recycle)
                .expect("reuse decode");
            reuse_dec_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            d.recycle_buffers_into(&mut recycle);
        }

        let stats = |v: &mut Vec<f64>| -> (f64, f64) {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[0], v[v.len() / 2])
        };
        let (fe_min, fe_med) = stats(&mut fresh_enc_ms);
        let (re_min, re_med) = stats(&mut reuse_enc_ms);
        let (fd_min, fd_med) = stats(&mut fresh_dec_ms);
        let (rd_min, rd_med) = stats(&mut reuse_dec_ms);
        eprintln!(
            "wire_reuse_microbench_30mib: snap={wire_len_mib:.2} MiB wire={} bytes iters={iters}",
            ref_wire.len()
        );
        eprintln!(
            "  encode fresh: min={fe_min:.2} ms med={fe_med:.2} ms | reuse: min={re_min:.2} ms med={re_med:.2} ms | delta_med={:+.2} ms",
            re_med - fe_med
        );
        eprintln!(
            "  decode fresh: min={fd_min:.2} ms med={fd_med:.2} ms | reuse: min={rd_min:.2} ms med={rd_med:.2} ms | delta_med={:+.2} ms",
            rd_med - fd_med
        );
    }

    #[test]
    fn parse_wire_view_and_decode_slice_bit_exact_across_formats() {
        let snap = make_synthetic_snapshot(2, 513, 197);
        for fmt in [
            SnapshotWireFormat::F32,
            SnapshotWireFormat::Bf16,
            SnapshotWireFormat::Q8,
            SnapshotWireFormat::Hybrid,
        ] {
            let wire = snap.to_wire_bytes_with_format(fmt);
            let full = SessionSnapshot::from_wire_bytes(&wire).expect("from_wire_bytes");
            let view = SessionSnapshot::parse_wire_view(&wire).expect("parse_wire_view");
            assert_eq!(view.past_len, full.kv.past_len);
            assert_eq!(view.layers_kv_base, full.kv.layers_kv_base);
            assert_eq!(view.tokens, full.tokens);
            assert_eq!(view.layers_k.len(), full.kv.layers_k.len());
            for (li, (kw, vw)) in view.layers_k.iter().zip(&view.layers_v).enumerate() {
                let mut k_out = vec![0.0f32; kw.count];
                decode_wire_floats_into_slice(kw.src, &mut k_out, kw.fmt);
                assert_f32_bits_eq(&k_out, &full.kv.layers_k[li]);

                let mut v_out = vec![0.0f32; vw.count];
                decode_wire_floats_into_slice(vw.src, &mut v_out, vw.fmt);
                assert_f32_bits_eq(&v_out, &full.kv.layers_v[li]);
            }
            let dex = full.extra.as_ref().unwrap();
            assert_eq!(view.extra_tensors.len(), dex.tensors.len());
            for ((v_name, v_slice), (f_name, f_vals)) in
                view.extra_tensors.iter().zip(&dex.tensors)
            {
                assert_eq!(*v_name, f_name.as_str());
                let mut out = vec![0.0f32; v_slice.count];
                decode_wire_floats_into_slice(v_slice.src, &mut out, v_slice.fmt);
                assert_f32_bits_eq(&out, f_vals);
            }
            if let Some(lw) = view.last_logits {
                let mut out = vec![0.0f32; lw.count];
                decode_wire_floats_into_slice(lw.src, &mut out, lw.fmt);
                assert_f32_bits_eq(&out, dex.last_logits.as_ref().unwrap());
            }
        }
    }

    #[test]
    fn write_wire_parts_into_and_branchless_q8_match_to_wire_bytes_exact() {
        let mut snap = make_synthetic_snapshot(2, 40_000, 20_000);
        // Inject zeros, NaN, +/-Inf blocks into layer 0 to verify branchless Q8 fallback parity.
        snap.kv.layers_k[0][0..64].fill(0.0);
        snap.kv.layers_k[0][64] = f32::NAN;
        snap.kv.layers_k[0][65] = f32::INFINITY;
        snap.kv.layers_k[0][66] = f32::NEG_INFINITY;

        for fmt in [
            SnapshotWireFormat::F32,
            SnapshotWireFormat::Bf16,
            SnapshotWireFormat::Q8,
            SnapshotWireFormat::Hybrid,
        ] {
            let expected = snap.to_wire_bytes_with_format(fmt);
            let mut got_buf = Vec::new();
            let layers_k: Vec<&[f32]> = snap.kv.layers_k.iter().map(Vec::as_slice).collect();
            let layers_v: Vec<&[f32]> = snap.kv.layers_v.iter().map(Vec::as_slice).collect();
            let ex = snap.extra.as_ref().unwrap();
            let extra_tensors: Vec<(&str, &[f32])> = ex
                .tensors
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            let u32_vecs: Vec<(&str, &[u32])> = ex
                .u32_vecs
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            let scalars: Vec<(&str, u64)> =
                ex.scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let parts = SessionWireExportParts {
                past_len: snap.kv.past_len,
                layers_k: &layers_k,
                layers_v: &layers_v,
                layers_kv_base: &snap.kv.layers_kv_base,
                tokens: &snap.tokens,
                extra_tensors: &extra_tensors,
                u32_vecs: &u32_vecs,
                scalars: &scalars,
                last_logits: ex.last_logits.as_deref(),
                has_extra: true,
            };
            let n = SessionSnapshot::write_wire_parts_into(&parts, fmt, &mut got_buf);
            assert_eq!(n, expected.len());
            assert_eq!(&got_buf[..n], expected.as_slice());

            // Also verify NaN/Inf fallback block quantizes NaN/Inf to 0 without tainting finite siblings.
            if fmt == SnapshotWireFormat::Q8 {
                let dec = SessionSnapshot::from_wire_bytes(&got_buf[..n]).expect("decode nan/inf");
                assert!(dec.kv.layers_k[0][0..64].iter().all(|&x| x == 0.0));
                assert_eq!(dec.kv.layers_k[0][64], 0.0);
                assert_eq!(dec.kv.layers_k[0][65], 0.0);
                assert_eq!(dec.kv.layers_k[0][66], 0.0);
                assert!(
                    (dec.kv.layers_k[0][67] - snap.kv.layers_k[0][67]).abs() <= 0.1,
                    "finite element in NaN/Inf block should still decode accurately"
                );
            }
        }
    }
}
