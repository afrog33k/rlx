#!/usr/bin/env python3
"""Run 1+3 (1 warmup + 3 measured) warm-floor certification runs on odin 0000:03:00.0 for Wave 4D-6."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

RUNNER = "/mnt/nvme/build/rlx-wave4d5/wave4d5_run.py"
BIN = "/mnt/nvme/build/rlx-wave4d6/target/release/examples/qwen4_bench"
TARGET_BDF = "0000:03:00.0"
LOG_DIR = Path("/mnt/nvme/build/rlx-wave4d6/final_cert_logs_w4d6")
QUICKSORT_PROMPT = (
    "Write a concise step-by-step explanation of how quicksort works, "
    "including pivot selection, partitioning, and time complexity."
)

SUITES = [
    {
        "name": "m1_oracle",
        "mode": "m1",
        "cap": "2048",
        "max_tokens": "64",
        "prompt": "Explain why 2 + 2 = 4 in one sentence.",
        "expected_sha": "ebdb4331049bff0f",
    },
    {
        "name": "dflash_oracle",
        "mode": "dflash",
        "cap": "2040",
        "max_tokens": "64",
        "prompt": "Explain why 2 + 2 = 4 in one sentence.",
        "expected_sha": "ebdb4331049bff0f",
    },
    {
        "name": "dflash_quicksort",
        "mode": "dflash",
        "cap": "2040",
        "max_tokens": "128",
        "prompt": QUICKSORT_PROMPT,
        "expected_sha": "8a643e0b0ce4c35d",
    },
]


def parse_metrics(text: str, mode: str) -> dict:
    out: dict = {}
    m_gen = re.search(r"^generated_ids=(.+)$", text, re.M)
    if m_gen:
        gen_ids = m_gen.group(1).strip()
        out["generated_sha256_16"] = hashlib.sha256(gen_ids.encode("utf-8")).hexdigest()[:16]
    m_sha = re.search(r'"generated_sha256_16":\s*"([0-9a-f]+)"', text)
    if m_sha:
        out["generated_sha256_16"] = m_sha.group(1)
    m_nodes = re.findall(r"captured (\d+) steps as (\d+) hipGraph nodes", text)
    if m_nodes:
        out["captured_graphs"] = [(int(s), int(n)) for s, n in m_nodes]
    m_ord = re.search(r'"hip_visible_devices":\s*(\d+)', text)
    if m_ord:
        out["hip_visible_devices"] = int(m_ord.group(1))
    if mode == "m1":
        for pat, key in [
            (r"prefill_ms=([0-9.]+)", "prefill_ms"),
            (r"decode_tok_s=([0-9.]+)", "decode_tok_s"),
            (r"warm_tok_s=([0-9.]+)", "warm_tok_s"),
            (r"itl_p50_ms=([0-9.]+)", "itl_p50_ms"),
            (r"itl_p99_ms=([0-9.]+)", "itl_p99_ms"),
        ]:
            mm = re.search(pat, text)
            if mm:
                out[key] = float(mm.group(1))
    else:
        for pat, key, cast in [
            (r"rounds=(\d+)", "rounds", int),
            (r"drafted=(\d+)", "drafted", int),
            (r"accepted=(\d+)", "accepted", int),
            (r"emitted=(\d+)", "emitted", int),
            (r"al=([0-9.]+)", "al", float),
            (r"accept_rate=([0-9.]+)", "accept_rate", float),
            (r"prefill_ms=([0-9.]+)", "prefill_ms", float),
            (r"draft_ms=([0-9.]+)", "draft_ms", float),
            (r"verify_ms=([0-9.]+)", "verify_ms", float),
            (r"commit_ms=([0-9.]+)", "commit_ms", float),
            (r"inject_ms=([0-9.]+)", "inject_ms", float),
            (r"warm_tok_s=([0-9.]+)", "warm_tok_s", float),
        ]:
            mm = re.search(pat, text)
            if mm:
                out[key] = cast(mm.group(1))
        if out.get("rounds"):
            out["verify_ms_per_round"] = round(out["verify_ms"] / out["rounds"], 2)
            out["draft_ms_per_round"] = round(out["draft_ms"] / out["rounds"], 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="append", default=[])
    ap.add_argument("--only-warmup", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    selected = set(args.suite)
    indices = (0,) if args.only_warmup else (0, 1, 2, 3)

    for suite in SUITES:
        if selected and suite["name"] not in selected:
            continue
        warmup_metrics = None
        suite_runs = []
        for idx in indices:
            tag = "warmup" if idx == 0 else f"r{idx}"
            log_path = LOG_DIR / f"{suite['name']}_{tag}.log"
            if log_path.exists():
                prev = log_path.read_text()
                m_prev = parse_metrics(prev, suite["mode"])
                has_done = ("decode_tokens=" in prev) or ("qwen4_dflash:" in prev)
                if has_done and m_prev.get("generated_sha256_16") == suite["expected_sha"]:
                    print(f"[cert] reusing {suite['name']} {tag}: {json.dumps(m_prev)}", flush=True)
                    if idx == 0:
                        warmup_metrics = m_prev
                    else:
                        suite_runs.append(m_prev)
                    continue
            if args.summarize_only:
                raise RuntimeError(f"Missing completed log for {suite['name']} {tag}: {log_path}")
            cmd = [
                sys.executable,
                RUNNER,
                "--target-bdf",
                TARGET_BDF,
                "--bin",
                BIN,
                "--mode",
                suite["mode"],
                "--cap",
                suite["cap"],
                "--max-tokens",
                suite["max_tokens"],
                "--prompt",
                suite["prompt"],
                "--exec-mode",
                "graph",
                "--log-file",
                str(log_path),
            ]
            if suite["mode"] == "dflash":
                cmd.append("--shared-params")
            print(f"[cert] running {suite['name']} {tag} ({idx}/3)...", flush=True)
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"{suite['name']} {tag} failed with rc={proc.returncode}")
            text = log_path.read_text()
            metrics = parse_metrics(text, suite["mode"])
            if metrics.get("generated_sha256_16") != suite["expected_sha"]:
                raise RuntimeError(
                    f"{suite['name']} {tag} hash mismatch: "
                    f"{metrics.get('generated_sha256_16')} != {suite['expected_sha']}"
                )
            if idx == 0:
                warmup_metrics = metrics
            else:
                suite_runs.append(metrics)
            print(f"[cert] {suite['name']} {tag}: {json.dumps(metrics)}", flush=True)
        results[suite["name"]] = {"warmup": warmup_metrics, "runs": suite_runs}

    if not selected and not args.only_warmup:
        summary_path = LOG_DIR / "cert_summary.json"
        summary_path.write_text(json.dumps(results, indent=2))
        print("=== CERT_SUMMARY_WRITTEN ===", summary_path)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
