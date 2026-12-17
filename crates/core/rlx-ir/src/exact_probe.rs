// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! 0-ULP bitwise / cross-batch exactness probe (`rlx-ir::exact_probe`).
//!
//! Speculative verification (`M = 2..16`) must produce **0-ULP identical**
//! logits/activations per row to `M = 1` autoregressive decode when given
//! identical token inputs, so borderline tokens never flip between AR and
//! DFlash verify. This module provides reusable ULP-distance diagnostics and
//! cross-`M` consistency assertions.

use std::fmt;

/// First (or worst) ULP mismatch recorded by [`probe_ulp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UlpMismatch {
    pub index: usize,
    pub lhs: f32,
    pub rhs: f32,
    pub ulps: u32,
}

/// Summary of an elementwise ULP comparison between two equal-length buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactProbeReport {
    pub len: usize,
    pub max_ulps: u32,
    pub max_abs_diff: f32,
    pub mismatches: usize,
    pub first_mismatch: Option<UlpMismatch>,
}

impl ExactProbeReport {
    /// True when every element has `ulps == 0` and the buffer lengths match.
    pub fn is_zero_ulp(&self) -> bool {
        self.mismatches == 0 && self.max_ulps == 0
    }
}

impl fmt::Display for ExactProbeReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "len={} max_ulps={} max_abs_diff={:e} mismatches={}",
            self.len, self.max_ulps, self.max_abs_diff, self.mismatches
        )?;
        if let Some(m) = self.first_mismatch {
            write!(
                f,
                " first=(idx={}, lhs={:?}[0x{:08x}], rhs={:?}[0x{:08x}], ulps={})",
                m.index,
                m.lhs,
                m.lhs.to_bits(),
                m.rhs,
                m.rhs.to_bits(),
                m.ulps
            )?;
        }
        Ok(())
    }
}

/// Ordered IEEE-754 representation so adjacent finite `f32` values differ by 1
/// and `+0.0` / `-0.0` map to the same canonical zero (`0x8000_0000`).
#[inline]
fn ordered_f32_bits(x: f32) -> u32 {
    if x == 0.0 {
        return 0x8000_0000;
    }
    let b = x.to_bits();
    if (b & 0x8000_0000) != 0 {
        0x8000_0000u32.wrapping_sub(b & 0x7fff_ffff)
    } else {
        b | 0x8000_0000
    }
}

/// Distance in ULPs between two `f32` values (`u32::MAX` if either is NaN).
#[inline]
pub fn ulp_diff(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    ordered_f32_bits(a).abs_diff(ordered_f32_bits(b))
}

/// Maximum ULP distance across two slices (panics on length mismatch).
pub fn max_ulps(a: &[f32], b: &[f32]) -> u32 {
    assert_eq!(
        a.len(),
        b.len(),
        "exact_probe::max_ulps length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ulp_diff(x, y))
        .max()
        .unwrap_or(0)
}

/// Compare two `f32` slices and produce an [`ExactProbeReport`].
pub fn probe_ulp(a: &[f32], b: &[f32]) -> ExactProbeReport {
    assert_eq!(
        a.len(),
        b.len(),
        "exact_probe::probe_ulp length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    let mut max_u = 0u32;
    let mut max_abs = 0.0f32;
    let mut mismatches = 0usize;
    let mut first_mismatch = None;

    for (idx, (&lhs, &rhs)) in a.iter().zip(b.iter()).enumerate() {
        let u = ulp_diff(lhs, rhs);
        let abs = if lhs.is_nan() || rhs.is_nan() {
            f32::NAN
        } else {
            (lhs - rhs).abs()
        };
        if u > 0 {
            mismatches += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(UlpMismatch {
                    index: idx,
                    lhs,
                    rhs,
                    ulps: u,
                });
            }
        }
        if u > max_u {
            max_u = u;
        }
        if abs.is_nan() || abs > max_abs {
            max_abs = abs;
        }
    }

    ExactProbeReport {
        len: a.len(),
        max_ulps: max_u,
        max_abs_diff: max_abs,
        mismatches,
        first_mismatch,
    }
}

/// Assert `0`-ULP equality (`max_ulps == 0`) between `a` and `b`.
pub fn assert_zero_ulp(label: &str, a: &[f32], b: &[f32]) -> ExactProbeReport {
    let report = probe_ulp(a, b);
    assert!(
        report.is_zero_ulp(),
        "exact_probe[{label}] expected 0-ULP identity, got {report}"
    );
    report
}

/// Assert that every row `0..m` of a batched `[m, width]` output matches `m1_row`
/// (`[width]`) with `0` ULPs when run on identical row activations.
pub fn assert_cross_m_zero_ulp(
    label: &str,
    m1_row: &[f32],
    m_batch: &[f32],
    m: usize,
    width: usize,
) {
    assert_eq!(m1_row.len(), width, "{label}: m1_row len mismatch");
    assert_eq!(
        m_batch.len(),
        m * width,
        "{label}: m_batch len mismatch for m={m}, width={width}"
    );
    for r in 0..m {
        let row = &m_batch[r * width..(r + 1) * width];
        let row_label = format!("{label}[m={m},row={r}]");
        assert_zero_ulp(&row_label, m1_row, row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_ulp_treats_signed_zeros_and_identical_bits_as_exact() {
        let a = [0.0f32, 1.0, -42.5, f32::INFINITY];
        let b = [-0.0f32, 1.0, -42.5, f32::INFINITY];
        let rep = assert_zero_ulp("signed_zero", &a, &b);
        assert!(rep.is_zero_ulp());
        assert_eq!(max_ulps(&a, &b), 0);
    }

    #[test]
    fn ulp_diff_counts_adjacent_floats_and_crosses_zero() {
        let one = 1.0f32;
        let next = f32::from_bits(one.to_bits() + 1);
        assert_eq!(ulp_diff(one, next), 1);

        let pos_min = f32::from_bits(1);
        let neg_min = -pos_min;
        assert_eq!(ulp_diff(pos_min, neg_min), 2);
    }

    #[test]
    fn nan_reports_max_ulps_mismatch() {
        let rep = probe_ulp(&[1.0, f32::NAN], &[1.0, 1.0]);
        assert!(!rep.is_zero_ulp());
        assert_eq!(rep.max_ulps, u32::MAX);
        assert_eq!(rep.mismatches, 1);
        assert_eq!(rep.first_mismatch.unwrap().index, 1);
    }

    #[test]
    fn cross_m_zero_ulp_validates_all_rows() {
        let m1 = [1.25f32, -0.5, 3.0, 0.0];
        let mut batch = Vec::new();
        for _ in 0..16 {
            batch.extend_from_slice(&m1);
        }
        assert_cross_m_zero_ulp("m16", &m1, &batch, 16, 4);
    }
}
