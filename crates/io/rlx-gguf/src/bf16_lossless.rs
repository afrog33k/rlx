// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lossless BF16 dominant-exponent-window + escape codec (`Bits3` = 11-bit, `Bits4` = 12-bit).
//!
//! Preserves every single IEEE BF16 bit pattern (including `-0.0`, subnormals, `+/-Inf`,
//! and all NaN payloads) bit-for-bit across encode -> decode and fused `matvec_f32`.
//! Each BF16 value is split into:
//! - `raw_plane`: 1 sign bit `(b >> 8) & 0x80` combined with 7 mantissa bits `b & 0x7f`;
//! - `exp_plane`: a 3-bit (`0..6`, escape `7`) or 4-bit (`0..14`, escape `15`) offset relative to
//!   its row's dominant contiguous exponent window `[base_exp, base_exp + W - 1]`.
//! Out-of-window exponents emit the sentinel index and record the true 8-bit exponent in `escapes`.

use std::convert::TryInto;

use anyhow::{Result, bail};
use rayon::prelude::*;

const WIRE_MAGIC: &[u8; 8] = b"RLXB16P1";

/// Width of the per-row relative exponent index in bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExpWindowBits {
    /// 3-bit exponent code (window width 7 + escape sentinel 7) -> 11 bits + tiny escape tail.
    Bits3 = 3,
    /// 4-bit exponent code (window width 15 + escape sentinel 15) -> 12 bits + tiny escape tail.
    Bits4 = 4,
}

impl ExpWindowBits {
    #[inline]
    pub const fn window_width(self) -> usize {
        match self {
            Self::Bits3 => 7,
            Self::Bits4 => 15,
        }
    }

    #[inline]
    pub const fn sentinel(self) -> u8 {
        match self {
            Self::Bits3 => 7,
            Self::Bits4 => 15,
        }
    }

    #[inline]
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            3 => Ok(Self::Bits3),
            4 => Ok(Self::Bits4),
            _ => bail!("bf16_lossless: unsupported window bit width {v}"),
        }
    }
}

/// Per-row exponent-window and escape slice descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16RowMeta {
    pub base_exp: u8,
    pub escape_offset: u32,
    pub escape_count: u32,
}

/// Losslessly packed `[rows, cols]` BF16 matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBf16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub mode: ExpWindowBits,
    /// Sign + 7-bit mantissa packed 1 byte per element: `((b >> 8) as u8 & 0x80) | (b as u8 & 0x7f)`.
    pub raw_plane: Vec<u8>,
    /// Row-major packed 3-bit or 4-bit relative exponent codes (`exp_stride_bytes` per row).
    pub exp_plane: Vec<u8>,
    pub row_meta: Vec<Bf16RowMeta>,
    /// Exact 8-bit IEEE BF16 exponents for escaped elements in row-major order.
    pub escapes: Vec<u8>,
}

#[inline]
const fn exp_row_bytes(cols: usize, mode: ExpWindowBits) -> usize {
    match mode {
        ExpWindowBits::Bits3 => (cols * 3).div_ceil(8),
        ExpWindowBits::Bits4 => cols.div_ceil(2),
    }
}

#[inline]
fn best_window_base(row: &[u16], width: usize) -> u8 {
    let mut hist = [0u32; 256];
    for &b in row {
        hist[((b >> 7) & 0xff) as usize] += 1;
    }
    let mut cur: u32 = hist[..width].iter().sum();
    let mut best_sum = cur;
    let mut best_base = 0usize;
    let max_base = 256 - width;
    for start in 1..=max_base {
        cur = cur - hist[start - 1] + hist[start + width - 1];
        if cur > best_sum {
            best_sum = cur;
            best_base = start;
        }
    }
    best_base as u8
}

/// Encode a row-major `[rows, cols]` BF16 bit slice without any loss of bits.
pub fn encode_bf16_matrix(
    src_bits: &[u16],
    rows: usize,
    cols: usize,
    mode: ExpWindowBits,
) -> PackedBf16Matrix {
    assert_eq!(
        src_bits.len(),
        rows * cols,
        "bf16_lossless: src_bits length {} != rows*cols ({rows}*{cols})",
        src_bits.len()
    );

    let elem_count = rows * cols;
    let exp_stride = exp_row_bytes(cols, mode);
    let mut raw_plane = vec![0u8; elem_count];
    let mut exp_plane = vec![0u8; rows * exp_stride];
    let mut row_meta = Vec::with_capacity(rows);
    let mut escapes = Vec::new();
    let width = mode.window_width();
    let sentinel = mode.sentinel();

    for r in 0..rows {
        let row = &src_bits[r * cols..(r + 1) * cols];
        let base_exp = if cols == 0 {
            0
        } else {
            best_window_base(row, width)
        };
        let esc_off = escapes.len() as u32;
        let raw_row = &mut raw_plane[r * cols..(r + 1) * cols];
        let exp_row = &mut exp_plane[r * exp_stride..(r + 1) * exp_stride];

        match mode {
            ExpWindowBits::Bits4 => {
                for (c, &b) in row.iter().enumerate() {
                    raw_row[c] = (((b >> 8) as u8) & 0x80) | ((b as u8) & 0x7f);
                    let exp = ((b >> 7) & 0xff) as u8;
                    let code = if exp >= base_exp && (exp - base_exp) < width as u8 {
                        exp - base_exp
                    } else {
                        escapes.push(exp);
                        sentinel
                    };
                    let byte_idx = c >> 1;
                    if (c & 1) == 0 {
                        exp_row[byte_idx] = code;
                    } else {
                        exp_row[byte_idx] |= code << 4;
                    }
                }
            }
            ExpWindowBits::Bits3 => {
                let mut bit_buf: u32 = 0;
                let mut bit_len: u32 = 0;
                let mut out_idx = 0usize;
                for (c, &b) in row.iter().enumerate() {
                    raw_row[c] = (((b >> 8) as u8) & 0x80) | ((b as u8) & 0x7f);
                    let exp = ((b >> 7) & 0xff) as u8;
                    let code = if exp >= base_exp && (exp - base_exp) < width as u8 {
                        exp - base_exp
                    } else {
                        escapes.push(exp);
                        sentinel
                    };
                    bit_buf |= (code as u32) << bit_len;
                    bit_len += 3;
                    while bit_len >= 8 {
                        exp_row[out_idx] = (bit_buf & 0xff) as u8;
                        out_idx += 1;
                        bit_buf >>= 8;
                        bit_len -= 8;
                    }
                }
                if bit_len > 0 {
                    exp_row[out_idx] = (bit_buf & 0xff) as u8;
                }
            }
        }

        let esc_cnt = (escapes.len() as u32) - esc_off;
        row_meta.push(Bf16RowMeta {
            base_exp,
            escape_offset: esc_off,
            escape_count: esc_cnt,
        });
    }

    PackedBf16Matrix {
        rows,
        cols,
        mode,
        raw_plane,
        exp_plane,
        row_meta,
        escapes,
    }
}

#[inline]
fn decode_row_into(
    raw_row: &[u8],
    exp_row: &[u8],
    meta: Bf16RowMeta,
    escapes: &[u8],
    cols: usize,
    mode: ExpWindowBits,
    out_row: &mut [u16],
) {
    let sentinel = mode.sentinel();
    let base = meta.base_exp;
    let esc_slice = &escapes[meta.escape_offset as usize..];
    let mut esc_cursor = 0usize;

    match mode {
        ExpWindowBits::Bits4 => {
            for c in 0..cols {
                let packed = exp_row[c >> 1];
                let code = if (c & 1) == 0 {
                    packed & 0x0f
                } else {
                    packed >> 4
                };
                let exp = if code == sentinel {
                    let e = esc_slice[esc_cursor];
                    esc_cursor += 1;
                    e
                } else {
                    base + code
                };
                let raw = raw_row[c];
                out_row[c] =
                    (((raw & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((raw & 0x7f) as u16);
            }
        }
        ExpWindowBits::Bits3 => {
            let mut bit_buf: u32 = 0;
            let mut bit_len: u32 = 0;
            let mut in_idx = 0usize;
            for c in 0..cols {
                while bit_len < 3 {
                    let byte = exp_row.get(in_idx).copied().unwrap_or(0) as u32;
                    in_idx += 1;
                    bit_buf |= byte << bit_len;
                    bit_len += 8;
                }
                let code = (bit_buf & 0x07) as u8;
                bit_buf >>= 3;
                bit_len -= 3;
                let exp = if code == sentinel {
                    let e = esc_slice[esc_cursor];
                    esc_cursor += 1;
                    e
                } else {
                    base + code
                };
                let raw = raw_row[c];
                out_row[c] =
                    (((raw & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((raw & 0x7f) as u16);
            }
        }
    }
}

/// Reconstruct the exact row-major BF16 bit array (`0` bits altered).
pub fn decode_bf16_matrix(packed: &PackedBf16Matrix) -> Vec<u16> {
    let mut out = vec![0u16; packed.rows * packed.cols];
    let exp_stride = exp_row_bytes(packed.cols, packed.mode);
    for r in 0..packed.rows {
        let raw_row = &packed.raw_plane[r * packed.cols..(r + 1) * packed.cols];
        let exp_row = &packed.exp_plane[r * exp_stride..(r + 1) * exp_stride];
        let out_row = &mut out[r * packed.cols..(r + 1) * packed.cols];
        decode_row_into(
            raw_row,
            exp_row,
            packed.row_meta[r],
            &packed.escapes,
            packed.cols,
            packed.mode,
            out_row,
        );
    }
    out
}

#[inline]
fn row_dot_f32(
    raw_row: &[u8],
    exp_row: &[u8],
    meta: Bf16RowMeta,
    escapes: &[u8],
    x: &[f32],
    mode: ExpWindowBits,
) -> f32 {
    let cols = x.len();
    let sentinel = mode.sentinel();
    let base = meta.base_exp;
    let esc_slice = &escapes[meta.escape_offset as usize..];
    let mut esc_cursor = 0usize;
    let mut acc = 0.0f32;

    match mode {
        ExpWindowBits::Bits4 => {
            for (c, &xv) in x.iter().enumerate().take(cols) {
                let packed = exp_row[c >> 1];
                let code = if (c & 1) == 0 {
                    packed & 0x0f
                } else {
                    packed >> 4
                };
                let exp = if code == sentinel {
                    let e = esc_slice[esc_cursor];
                    esc_cursor += 1;
                    e
                } else {
                    base + code
                };
                let raw = raw_row[c];
                let bits =
                    (((raw & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((raw & 0x7f) as u16);
                let w = f32::from_bits((bits as u32) << 16);
                acc += w * xv;
            }
        }
        ExpWindowBits::Bits3 => {
            let mut bit_buf: u32 = 0;
            let mut bit_len: u32 = 0;
            let mut in_idx = 0usize;
            for (c, &xv) in x.iter().enumerate().take(cols) {
                while bit_len < 3 {
                    let byte = exp_row.get(in_idx).copied().unwrap_or(0) as u32;
                    in_idx += 1;
                    bit_buf |= byte << bit_len;
                    bit_len += 8;
                }
                let code = (bit_buf & 0x07) as u8;
                bit_buf >>= 3;
                bit_len -= 3;
                let exp = if code == sentinel {
                    let e = esc_slice[esc_cursor];
                    esc_cursor += 1;
                    e
                } else {
                    base + code
                };
                let raw = raw_row[c];
                let bits =
                    (((raw & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((raw & 0x7f) as u16);
                let w = f32::from_bits((bits as u32) << 16);
                acc += w * xv;
            }
        }
    }
    acc
}

/// Fused bit-exact decode + F32 matrix-vector multiply `out = W_bf16 * x`.
/// Parallelized with `rayon` for `rows >= 64`.
pub fn matvec_f32(packed: &PackedBf16Matrix, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), packed.cols, "matvec_f32: input len mismatch");
    assert_eq!(out.len(), packed.rows, "matvec_f32: output len mismatch");
    let exp_stride = exp_row_bytes(packed.cols, packed.mode);
    if packed.rows >= 64 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let raw_row = &packed.raw_plane[r * packed.cols..(r + 1) * packed.cols];
            let exp_row = &packed.exp_plane[r * exp_stride..(r + 1) * exp_stride];
            *dst = row_dot_f32(
                raw_row,
                exp_row,
                packed.row_meta[r],
                &packed.escapes,
                x,
                packed.mode,
            );
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            let raw_row = &packed.raw_plane[r * packed.cols..(r + 1) * packed.cols];
            let exp_row = &packed.exp_plane[r * exp_stride..(r + 1) * exp_stride];
            *dst = row_dot_f32(
                raw_row,
                exp_row,
                packed.row_meta[r],
                &packed.escapes,
                x,
                packed.mode,
            );
        }
    }
}

impl PackedBf16Matrix {
    /// Total encoded storage in bytes across planes, row metadata, and escapes.
    pub fn packed_bytes(&self) -> usize {
        self.raw_plane.len() + self.exp_plane.len() + self.row_meta.len() * 9 + self.escapes.len()
    }

    /// Original uncompressed BF16 byte size (`rows * cols * 2`).
    pub fn original_bytes(&self) -> usize {
        self.rows * self.cols * 2
    }

    /// Packed size divided by original BF16 size (`< 1.0` saves space).
    pub fn compression_ratio(&self) -> f64 {
        let orig = self.original_bytes();
        if orig == 0 {
            1.0
        } else {
            self.packed_bytes() as f64 / orig as f64
        }
    }

    /// Fraction of elements that fell outside their row's exponent window.
    pub fn escape_rate(&self) -> f64 {
        let total = self.rows * self.cols;
        if total == 0 {
            0.0
        } else {
            self.escapes.len() as f64 / total as f64
        }
    }

    /// Serialize into a self-describing binary container (`RLXB16P1`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = 8
            + 8
            + 8
            + 1
            + 7
            + 8
            + self.raw_plane.len()
            + self.exp_plane.len()
            + self.row_meta.len() * 9
            + self.escapes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(WIRE_MAGIC);
        out.extend_from_slice(&(self.rows as u64).to_le_bytes());
        out.extend_from_slice(&(self.cols as u64).to_le_bytes());
        out.push(self.mode as u8);
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&(self.escapes.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.raw_plane);
        out.extend_from_slice(&self.exp_plane);
        for m in &self.row_meta {
            out.push(m.base_exp);
            out.extend_from_slice(&m.escape_offset.to_le_bytes());
            out.extend_from_slice(&m.escape_count.to_le_bytes());
        }
        out.extend_from_slice(&self.escapes);
        out
    }

    /// Parse a binary `RLXB16P1` buffer and validate lengths.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 40 || &bytes[..8] != WIRE_MAGIC {
            bail!("bf16_lossless: invalid magic or truncated header");
        }
        let rows = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let cols = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let mode = ExpWindowBits::from_u8(bytes[24])?;
        let esc_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;

        let raw_len = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("bf16_lossless: dimension overflow"))?;
        let exp_len = rows
            .checked_mul(exp_row_bytes(cols, mode))
            .ok_or_else(|| anyhow::anyhow!("bf16_lossless: exp plane overflow"))?;
        let meta_len = rows
            .checked_mul(9)
            .ok_or_else(|| anyhow::anyhow!("bf16_lossless: meta overflow"))?;
        let expected = 40usize
            .checked_add(raw_len)
            .and_then(|v| v.checked_add(exp_len))
            .and_then(|v| v.checked_add(meta_len))
            .and_then(|v| v.checked_add(esc_len))
            .ok_or_else(|| anyhow::anyhow!("bf16_lossless: payload size overflow"))?;
        if bytes.len() != expected {
            bail!(
                "bf16_lossless: expected {} payload bytes, got {}",
                expected,
                bytes.len()
            );
        }

        let mut off = 40;
        let raw_plane = bytes[off..off + raw_len].to_vec();
        off += raw_len;
        let exp_plane = bytes[off..off + exp_len].to_vec();
        off += exp_len;

        let mut row_meta = Vec::with_capacity(rows);
        for _ in 0..rows {
            let base_exp = bytes[off];
            let escape_offset = u32::from_le_bytes(bytes[off + 1..off + 5].try_into().unwrap());
            let escape_count = u32::from_le_bytes(bytes[off + 5..off + 9].try_into().unwrap());
            if (escape_offset as usize).saturating_add(escape_count as usize) > esc_len {
                bail!("bf16_lossless: row escape slice out of bounds");
            }
            row_meta.push(Bf16RowMeta {
                base_exp,
                escape_offset,
                escape_count,
            });
            off += 9;
        }
        let escapes = bytes[off..off + esc_len].to_vec();

        Ok(Self {
            rows,
            cols,
            mode,
            raw_plane,
            exp_plane,
            row_meta,
            escapes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_65536_bf16_bit_patterns_roundtrip_bit_exact() {
        let patterns: Vec<u16> = (0..=u16::MAX).collect();
        // Reshape as 256 x 256 so every exponent distribution appears across slices.
        for mode in [ExpWindowBits::Bits3, ExpWindowBits::Bits4] {
            let packed = encode_bf16_matrix(&patterns, 256, 256, mode);
            let decoded = decode_bf16_matrix(&packed);
            assert_eq!(decoded, patterns, "bit mismatch for mode={mode:?}");

            // Also test single-row containing all 65536 patterns (exercises high escape density).
            let packed_row = encode_bf16_matrix(&patterns, 1, 65536, mode);
            let decoded_row = decode_bf16_matrix(&packed_row);
            assert_eq!(
                decoded_row, patterns,
                "1-row bit mismatch for mode={mode:?}"
            );
        }
    }

    #[test]
    fn realistic_weights_compress_and_match_f32_matvec_zero_ulp() {
        let (rows, cols) = (128usize, 512usize);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u01 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = (state >> 40) as u32;
            (bits as f32) / (1u32 << 24) as f32
        };

        let mut weights_bf16 = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            // Sum of 6 uniforms approximates centered normal distribution (~1e-3..1e-1).
            let mut s = 0.0f32;
            for _ in 0..6 {
                s += next_u01() - 0.5;
            }
            let w = s * 0.05;
            weights_bf16.push((w.to_bits() >> 16) as u16);
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c % 31) as f32 - 15.0) * 0.03).collect();

        let mut want = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                let w = f32::from_bits((weights_bf16[r * cols + c] as u32) << 16);
                acc += w * x[c];
            }
            want[r] = acc;
        }

        for mode in [ExpWindowBits::Bits3, ExpWindowBits::Bits4] {
            let packed = encode_bf16_matrix(&weights_bf16, rows, cols, mode);
            assert!(
                packed.compression_ratio() < 0.80,
                "expected <0.80 compression ratio for {mode:?}, got {}",
                packed.compression_ratio()
            );
            assert_eq!(decode_bf16_matrix(&packed), weights_bf16);

            let mut got = vec![0.0f32; rows];
            matvec_f32(&packed, &x, &mut got);
            for r in 0..rows {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "0-ULP matvec mismatch at row {r} ({mode:?})"
                );
            }

            let wire = packed.to_bytes();
            let parsed = PackedBf16Matrix::from_bytes(&wire).expect("parse wire");
            assert_eq!(parsed, packed);
        }

        assert!(PackedBf16Matrix::from_bytes(b"BAD").is_err());
    }
}
