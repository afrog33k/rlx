#!/usr/bin/env python3
"""Run RLX's machine-checked formal verification suite (TLA+, Dafny, Z3, Kani, Miri).

Enforces the Rattle-inspired zero-escape-hatch audit before running checkers,
parses structured counts from each verifier, and optionally writes a JSON receipt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tla_assume_comment", re.compile(r"\bAXIOM\b|\bsorry\b|\badmit\b")),
    ("dafny_axiom", re.compile(r"\{:axiom\}|\badmit\b")),
    ("dafny_assume", re.compile(r"\bassume\b(?![\s_]*(?:\{|/))")),
    ("rust_kani_assume_false", re.compile(r"kani::assume\s*\(\s*false\s*\)")),
    ("rust_assume", re.compile(r"\bunchecked_assume\b")),
]

TLA_SPECS: list[tuple[str, str]] = [
    ("PipelineParallel.tla", "PipelineParallel.cfg"),
    ("DisaggPrefillDecode.tla", "DisaggPrefillDecode.cfg"),
    ("ArenaScheduleSafety.tla", "ArenaScheduleSafety.cfg"),
]

DAFNY_FILES: list[str] = [
    "ArenaRangeAndPlan.dfy",
    "RollingRingAndPager.dfy",
    "SnapshotWireCodec.dfy",
]

SMT_FILES: list[str] = [
    "byte_range_bv64.smt2",
    "arena_copy_bv64.smt2",
    "ring_slice_bv64.smt2",
]

KANI_TARGETS: list[tuple[str, str]] = [
    ("rlx-ir", "--lib"),
    ("rlx-compile", "--lib"),
]

MIRI_TARGETS: list[tuple[str, str, str]] = [
    ("rlx-ir", "--lib", "bytes::tests"),
    ("rlx-ir", "--lib", "arena_range::tests"),
    ("rlx-ir", "--lib", "lowp_codec::tests"),
    ("rlx-runtime", "--lib", "lm::snapshot_wire_tests::roundtrip_without_extra_and_rejects_bad_frames"),
    ("rlx-runtime", "--lib", "lm::snapshot_wire_tests::roundtrip_bit_exact_with_extra_and_unaligned_decode"),
]


def _run(
    cmd: list[str],
    cwd: Path,
    timeout_s: int = 300,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
    )


def _find_java() -> str | None:
    for cand in [
        "/opt/homebrew/opt/openjdk/bin/java",
        "/opt/homebrew/opt/openjdk@21/bin/java",
        shutil.which("java"),
    ]:
        if cand and Path(cand).is_file():
            res = subprocess.run([cand, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0:
                return cand
    return None


def _find_tla2tools() -> Path | None:
    env_jar = os.environ.get("TLA2TOOLS_JAR")
    candidates = [
        Path(env_jar) if env_jar else None,
        Path.home() / ".local" / "share" / "tla2tools" / "tla2tools.jar",
        Path("/usr/local/share/tla2tools/tla2tools.jar"),
    ]
    for p in candidates:
        if p and p.is_file():
            return p
    return None


def audit_holes() -> dict[str, Any]:
    """Scan formal specs and Kani proof blocks for banned escape hatches."""
    findings: list[dict[str, Any]] = []
    scan_paths: list[Path] = []
    for sub in ("formal/tla", "formal/dafny", "formal/smt", "formal/rattle"):
        d = REPO_ROOT / sub
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix in {".tla", ".dfy", ".smt2", ".rt", ".antt"}:
                    scan_paths.append(p)

    # For TLA+, allow top-level `ASSUME` (which is a verified assumption check, not an axiom),
    # and only check commented/proof holes or Dafny/Kani/SMT banned tokens.
    for p in scan_paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("//") or stripped.startswith("(*") or stripped.startswith("\\*") or stripped.startswith(";"):
                continue
            for label, rx in FORBIDDEN_PATTERNS:
                if p.suffix == ".tla" and label == "dafny_assume":
                    continue
                if p.suffix == ".dfy" and label == "tla_assume_comment":
                    continue
                if rx.search(line):
                    findings.append({
                        "file": str(p.relative_to(REPO_ROOT)),
                        "line": lineno,
                        "rule": label,
                        "text": stripped[:120],
                    })

    # Scan #[cfg(kani)] modules in crates/
    for p in sorted((REPO_ROOT / "crates").rglob("*.rs")):
        text = p.read_text(encoding="utf-8", errors="replace")
        if "#[cfg(kani)]" not in text:
            continue
        in_kani = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if "#[cfg(kani)]" in line:
                in_kani = True
            if in_kani and ("kani::assume" in line or "unchecked_assume" in line):
                findings.append({
                    "file": str(p.relative_to(REPO_ROOT)),
                    "line": lineno,
                    "rule": "kani_assume",
                    "text": line.strip()[:120],
                })

    return {
        "ok": len(findings) == 0,
        "scanned_files": len(scan_paths),
        "findings": findings,
    }


def run_tla(allow_missing: bool) -> dict[str, Any]:
    java = _find_java()
    jar = _find_tla2tools()
    if not java or not jar:
        msg = f"missing java ({java}) or tla2tools.jar ({jar})"
        return {"ok": allow_missing, "skipped": allow_missing, "reason": msg, "specs": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    tla_dir = REPO_ROOT / "formal" / "tla"
    for spec, cfg in TLA_SPECS:
        t0 = time.monotonic()
        proc = _run(
            [java, "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC", "-cleanup", "-workers", "auto", "-config", cfg, spec],
            cwd=tla_dir,
            timeout_s=180,
        )
        dt = round(time.monotonic() - t0, 2)
        m_states = re.findall(r"(\d+) states generated, (\d+) distinct states found", proc.stdout)
        states_gen = int(m_states[-1][0]) if m_states else 0
        states_dist = int(m_states[-1][1]) if m_states else 0
        ok = proc.returncode == 0 and "Model checking completed. No error has been found." in proc.stdout
        if not ok:
            all_ok = False
        results.append({
            "spec": spec,
            "ok": ok,
            "seconds": dt,
            "states_generated": states_gen,
            "distinct_states": states_dist,
            "returncode": proc.returncode,
            "tail": proc.stdout.splitlines()[-10:] if not ok else [],
        })
    return {"ok": all_ok, "skipped": False, "specs": results}


def run_dafny(allow_missing: bool) -> dict[str, Any]:
    dafny = shutil.which("dafny")
    if not dafny:
        return {"ok": allow_missing, "skipped": allow_missing, "reason": "dafny not found", "modules": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    for name in DAFNY_FILES:
        path = REPO_ROOT / "formal" / "dafny" / name
        t0 = time.monotonic()
        proc = _run([dafny, "verify", str(path)], cwd=REPO_ROOT, timeout_s=180)
        dt = round(time.monotonic() - t0, 2)
        m = re.search(r"(\d+) verified,\s*(\d+) errors?(?:,\s*(\d+) time outs?)?", proc.stdout)
        verified = int(m.group(1)) if m else 0
        errors = int(m.group(2)) if m else -1
        timeouts = int(m.group(3)) if (m and m.group(3)) else 0
        ok = proc.returncode == 0 and errors == 0 and timeouts == 0 and verified > 0
        if not ok:
            all_ok = False
        results.append({
            "module": name,
            "ok": ok,
            "seconds": dt,
            "verified": verified,
            "errors": errors,
            "timeouts": timeouts,
            "tail": proc.stdout.splitlines()[-10:] if not ok else [],
        })
    return {"ok": all_ok, "skipped": False, "modules": results}


def run_smt(allow_missing: bool) -> dict[str, Any]:
    z3 = shutil.which("z3")
    if not z3:
        return {"ok": allow_missing, "skipped": allow_missing, "reason": "z3 not found", "files": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    for name in SMT_FILES:
        path = REPO_ROOT / "formal" / "smt" / name
        t0 = time.monotonic()
        proc = _run([z3, "-T:20", str(path)], cwd=REPO_ROOT, timeout_s=60)
        dt = round(time.monotonic() - t0, 2)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        unsat_cnt = sum(1 for ln in lines if ln == "unsat")
        bad = [ln for ln in lines if ln in {"sat", "unknown", "timeout"} or "(error" in ln]
        want_checks = sum(
            1
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() == "(check-sat)"
        )
        ok = proc.returncode == 0 and not bad and unsat_cnt == want_checks
        if not ok:
            all_ok = False
        results.append({
            "file": name,
            "ok": ok,
            "seconds": dt,
            "unsat_checks": unsat_cnt,
            "expected_checks": want_checks,
            "bad_lines": bad,
        })
    return {"ok": all_ok, "skipped": False, "files": results}


def run_kani(allow_missing: bool) -> dict[str, Any]:
    kani = shutil.which("cargo-kani")
    if not kani:
        return {"ok": allow_missing, "skipped": allow_missing, "reason": "cargo-kani not found", "packages": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    for pkg, flag in KANI_TARGETS:
        t0 = time.monotonic()
        proc = _run(["cargo", "kani", "-p", pkg, flag], cwd=REPO_ROOT, timeout_s=300)
        dt = round(time.monotonic() - t0, 2)
        passed = len(re.findall(r"VERIFICATION:- SUCCESSFUL", proc.stdout))
        failed = len(re.findall(r"VERIFICATION:- FAILED", proc.stdout))
        ok = proc.returncode == 0 and passed > 0 and failed == 0
        if not ok:
            all_ok = False
        results.append({
            "package": pkg,
            "ok": ok,
            "seconds": dt,
            "harnesses_passed": passed,
            "harnesses_failed": failed,
            "tail": proc.stdout.splitlines()[-15:] if not ok else [],
        })
    return {"ok": all_ok, "skipped": False, "packages": results}


def run_miri(allow_missing: bool) -> dict[str, Any]:
    probe = _run(["cargo", "+nightly", "miri", "--version"], cwd=REPO_ROOT, timeout_s=30)
    if probe.returncode != 0:
        return {"ok": allow_missing, "skipped": allow_missing, "reason": "cargo +nightly miri unavailable", "runs": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    miri_env = {
        "MIRIFLAGS": "-Zmiri-deterministic-floats -Zmiri-disable-isolation",
        "RAYON_NUM_THREADS": "1",
    }
    for pkg, flag, flt in MIRI_TARGETS:
        t0 = time.monotonic()
        proc = _run(
            ["cargo", "+nightly", "miri", "test", "-p", pkg, flag, flt],
            cwd=REPO_ROOT,
            timeout_s=300,
            extra_env=miri_env,
        )
        dt = round(time.monotonic() - t0, 2)
        m = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed", proc.stdout)
        passed = sum(int(x[0]) for x in m)
        failed = sum(int(x[1]) for x in m)
        ok = proc.returncode == 0 and passed > 0 and failed == 0
        if not ok:
            all_ok = False
        results.append({
            "target": f"{pkg}::{flt}",
            "ok": ok,
            "seconds": dt,
            "passed": passed,
            "failed": failed,
            "tail": proc.stdout.splitlines()[-15:] if not ok else [],
        })
    return {"ok": all_ok, "skipped": False, "runs": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="RLX formal verification runner")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--audit-holes", action="store_true")
    ap.add_argument("--tla", action="store_true")
    ap.add_argument("--dafny", action="store_true")
    ap.add_argument("--smt", action="store_true")
    ap.add_argument("--kani", action="store_true")
    ap.add_argument("--miri", action="store_true")
    ap.add_argument("--allow-missing", default="", help="Comma-separated tools allowed to be missing (e.g. kani)")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if not any([args.all, args.audit_holes, args.tla, args.dafny, args.smt, args.kani, args.miri]):
        args.all = True

    allowed = {x.strip().lower() for x in args.allow_missing.split(",") if x.strip()}
    report: dict[str, Any] = {"ok": True}

    if args.all or args.audit_holes:
        holes = audit_holes()
        report["hole_audit"] = holes
        if not holes["ok"]:
            report["ok"] = False
            print(json.dumps(report, indent=2))
            return 1

    if args.all or args.tla:
        res = run_tla("tla" in allowed)
        report["tla"] = res
        if not res["ok"]:
            report["ok"] = False

    if args.all or args.dafny:
        res = run_dafny("dafny" in allowed)
        report["dafny"] = res
        if not res["ok"]:
            report["ok"] = False

    if args.all or args.smt:
        res = run_smt("smt" in allowed)
        report["smt"] = res
        if not res["ok"]:
            report["ok"] = False

    if args.all or args.kani:
        res = run_kani("kani" in allowed)
        report["kani"] = res
        if not res["ok"]:
            report["ok"] = False

    if args.all or args.miri:
        res = run_miri("miri" in allowed)
        report["miri"] = res
        if not res["ok"]:
            report["ok"] = False

    if args.json_out:
        out_p = Path(args.json_out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
