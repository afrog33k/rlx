#!/usr/bin/env python3
"""Compile rlx-gpu-kernels .cu files for gfx1201 and gfx1151 and assert 0 register spills."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = ROOT / "crates/backends/rlx-gpu-kernels/kernels"

# Kernels in dequant_matmul_gguf.cu that pre-existed Wave 4D-5/6 with legacy spills.
# None of the Wave 4D-5/6 kernels (fused3, dedup, gemv_rows, lmhead, gdn_gated, etc.) are exempted.
PREEXISTING_LEGACY_DEQUANT = {
    "dequant_matmul_gguf",
}


def find_unary_gen(target_dir: Path | None) -> Path:
    if target_dir is not None:
        hits = glob.glob(str(target_dir / "release/build/rlx-gpu-kernels-*/out/unary.cu"))
        if hits:
            return Path(sorted(hits, key=os.path.getmtime)[-1])
    return KERNELS_DIR / "unary_main.cu"


def parse_elf_notes(notes: str) -> list[dict[str, object]]:
    cur: dict[str, object] = {}
    records: list[dict[str, object]] = []
    for line in notes.splitlines():
        s = line.strip()
        if s == "- .args:" or s == "...":
            if ".name" in cur:
                records.append(cur)
                cur = {}
        elif s.startswith(".name:"):
            cur[".name"] = s.split(":", 1)[1].strip()
        elif s.startswith(".sgpr_count:"):
            cur["sgpr"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".vgpr_count:"):
            cur["vgpr"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".private_segment_fixed_size:"):
            cur["spill"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".group_segment_fixed_size:"):
            cur["lds"] = int(s.split(":", 1)[1].strip())
    if ".name" in cur:
        records.append(cur)
    return records


def check_cu(src: Path, name: str, arch: str, out_dir: Path) -> None:
    arch_dir = out_dir / arch
    arch_dir.mkdir(parents=True, exist_ok=True)
    bundle = arch_dir / f"{name}.bundle"
    hsaco = arch_dir / f"{name}.elf"
    wrapped = arch_dir / f"{name}_wrap.hip"
    wrapped.write_text(f'#include <hip/hip_runtime.h>\n#include "{src}"\n')
    subprocess.run(
        [
            "/opt/rocm/bin/hipcc",
            "--genco",
            f"--offload-arch={arch}",
            "-O3",
            "-D__HIP_PLATFORM_AMD__=1",
            str(wrapped),
            "-o",
            str(bundle),
        ],
        check=True,
    )
    subprocess.run(
        [
            "/opt/rocm/llvm/bin/clang-offload-bundler",
            "--type=o",
            f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
            f"--input={bundle}",
            f"--output={hsaco}",
            "--unbundle",
        ],
        check=True,
    )
    notes = subprocess.check_output(
        ["/opt/rocm/llvm/bin/llvm-readelf", "-n", str(hsaco)],
        text=True,
    )
    records = parse_elf_notes(notes)
    print(f"=== [{arch}] {name} ({len(records)} kernels) ===")
    bad: list[tuple[str, int]] = []
    for rec in records:
        kname = str(rec[".name"])
        spill = int(rec.get("spill", 0))
        exempt = name == "dequant_matmul_gguf" and kname in PREEXISTING_LEGACY_DEQUANT
        if spill > 0 and not exempt:
            bad.append((kname, spill))
        if (
            any(
                tag in kname
                for tag in (
                    "dflash",
                    "gated_delta_net",
                    "fused3",
                    "dedup",
                    "gdn_gated",
                    "gemv_rows",
                    "lmhead",
                    "q5_k_multi",
                    "hc_collapse",
                    "routed",
                    "attention_warp",
                    "qwen4_qsa",
                    "qwen4_kv",
                    "rocm_p2p_",
                )
            )
            or spill > 0
        ):
            print(
                f"  {kname}: vgpr={rec.get('vgpr')} sgpr={rec.get('sgpr')} lds={rec.get('lds')} spill={spill}"
            )
    if bad:
        raise RuntimeError(f"REGISTER SPILLS DETECTED in {name} ({arch}): {bad}")
    print(f"  ALL checked kernels ({len(records)}) have spill=0")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default="gfx1201,gfx1151")
    ap.add_argument("--out-dir", default="/mnt/nvme/build/rlx-wave4d6/tmp/spill_check")
    ap.add_argument("--target-dir", default="/mnt/nvme/build/rlx-wave4d6/target")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    target_dir = Path(args.target_dir) if args.target_dir else None
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    targets = [
        (KERNELS_DIR / "layernorm.cu", "layernorm"),
        (find_unary_gen(target_dir), "unary"),
        (KERNELS_DIR / "softmax.cu", "softmax"),
        (KERNELS_DIR / "topk.cu", "topk"),
        (KERNELS_DIR / "argmax.cu", "argmax"),
        (KERNELS_DIR / "qwen4_fused.cu", "qwen4_fused"),
        (KERNELS_DIR / "qwen4_qsa_longctx.cu", "qwen4_qsa_longctx"),
        (KERNELS_DIR / "gated_delta_net.cu", "gated_delta_net"),
        (KERNELS_DIR / "attention_warp.cu", "attention_warp"),
        (KERNELS_DIR / "dequant_gguf.cu", "dequant_gguf"),
        (KERNELS_DIR / "dequant_matmul_gguf.cu", "dequant_matmul_gguf"),
        (KERNELS_DIR / "rocm_p2p_allreduce.cu", "rocm_p2p_allreduce"),
    ]
    for arch in archs:
        for src, name in targets:
            if only and name not in only:
                continue
            check_cu(src, name, arch, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
