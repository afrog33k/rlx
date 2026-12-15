// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Linux PCI sysfs physical VRAM reader (`/sys/bus/pci/devices/<bdf>/mem_info_vram_*`).
//!
//! On AMD RDNA4 (e.g. Radeon AI PRO R9700), KFD can over-admit allocations past
//! physical VRAM and silently spill into system GTT instead of returning OOM,
//! while `hipMemGetInfo` can under-report free physical VRAM. Reading the kernel
//! `amdgpu` sysfs counters gives exact physical total/used VRAM in bytes.

use std::path::Path;

/// Physical VRAM occupancy reported by Linux `amdgpu` PCI sysfs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SysfsVramInfo {
    pub total_bytes: u64,
    pub used_bytes: u64,
}

impl SysfsVramInfo {
    /// Physical VRAM bytes remaining before GTT spillover.
    #[inline]
    pub fn free_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.used_bytes)
    }
}

/// Normalize a PCI BDF string (e.g. `"0000:C4:00.0"` -> `"0000:c4:00.0"`).
pub fn normalize_pci_bdf(bdf: &str) -> String {
    bdf.trim().to_ascii_lowercase()
}

/// Parse `mem_info_vram_total` and `mem_info_vram_used` file contents.
pub fn parse_sysfs_vram_pair(total_txt: &str, used_txt: &str) -> Option<SysfsVramInfo> {
    let total_bytes = total_txt.trim().parse::<u64>().ok()?;
    let used_bytes = used_txt.trim().parse::<u64>().ok()?;
    if total_bytes == 0 {
        return None;
    }
    Some(SysfsVramInfo {
        total_bytes,
        used_bytes,
    })
}

/// Query `/sys/bus/pci/devices/<bdf>/mem_info_vram_{total,used}`.
/// Returns `None` on non-Linux hosts or when sysfs files are absent.
pub fn query_pci_vram(bdf: &str) -> Option<SysfsVramInfo> {
    let norm = normalize_pci_bdf(bdf);
    if norm.is_empty() {
        return None;
    }
    let dir = Path::new("/sys/bus/pci/devices").join(norm);
    let total_txt = std::fs::read_to_string(dir.join("mem_info_vram_total")).ok()?;
    let used_txt = std::fs::read_to_string(dir.join("mem_info_vram_used")).ok()?;
    parse_sysfs_vram_pair(&total_txt, &used_txt)
}

/// Check whether `requested_bytes + headroom_bytes` fits in remaining physical VRAM.
/// Returns `Ok(())` if `bdf` is `None` or sysfs is unavailable.
pub fn check_vram_fit(
    bdf: Option<&str>,
    requested_bytes: u64,
    headroom_bytes: u64,
) -> Result<(), String> {
    let Some(bdf) = bdf else {
        return Ok(());
    };
    let Some(info) = query_pci_vram(bdf) else {
        return Ok(());
    };
    let free = info.free_bytes();
    let need = requested_bytes.saturating_add(headroom_bytes);
    if need > free {
        return Err(format!(
            "physical VRAM check failed on {}: need {:.2} MiB (alloc {:.2} MiB + headroom {:.2} MiB) > free {:.2} MiB (used {:.2} / total {:.2} MiB)",
            normalize_pci_bdf(bdf),
            need as f64 / (1024.0 * 1024.0),
            requested_bytes as f64 / (1024.0 * 1024.0),
            headroom_bytes as f64 / (1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0),
            info.used_bytes as f64 / (1024.0 * 1024.0),
            info.total_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_bdf_and_parses_vram_pair() {
        assert_eq!(normalize_pci_bdf(" 0000:C4:00.0\n"), "0000:c4:00.0");
        let info = parse_sysfs_vram_pair("34208743424\n", "62898176\n").unwrap();
        assert_eq!(info.total_bytes, 34_208_743_424);
        assert_eq!(info.used_bytes, 62_898_176);
        assert_eq!(info.free_bytes(), 34_145_845_248);
        assert!(parse_sysfs_vram_pair("0", "100").is_none());
        assert!(parse_sysfs_vram_pair("abc", "100").is_none());
    }
}
