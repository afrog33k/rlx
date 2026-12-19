---
name: rlx-formal-verify
description: Write, maintain, and machine-check TLA+, Dafny, Z3 BV64, Kani, and Miri formal verification proofs in RLX without weakening contracts or leaving proof holes.
license: MIT OR Apache-2.0
---

# Formal Verification Workflow in RLX

Inspired by `anthropics/rattle` (`skills/rattle/SKILL.md` and `THREAT_MODEL.md`), RLX pairs runtime code with multi-layer machine-checked proofs:

1. **TLA+ (`formal/tla/*.tla`):** Distributed pipeline orchestration, disaggregated handoff, rolling-window state transitions, and arena/ICB fence hazards (`tlc2.TLC`).
2. **Dafny (`formal/dafny/*.dfy`):** Total functional correctness, loop invariants, termination (`decreases`), sorted-sweep completeness, ring wrap bijection, LRU invariants, and snapshot wire roundtrip (`dafny verify`).
3. **Z3 SMT-LIB2 (`formal/smt/*.smt2`):** Universal $2^{64}$ 64-bit integer/bitvector overflow freedom and modulo slice equivalence (`z3`).
4. **Kani (`#[cfg(kani)]` harnesses in `rlx-ir`, `rlx-compile`):** Bit-precise symbolic verification over compiled Rust MIR (`cargo kani`).
5. **Miri (`cargo +nightly miri test`):** Undefined Behavior, aliasing provenance (Stacked/Tree Borrows), and pointer alignment checks.
6. **Rattle + AnTT reference (`formal/rattle/`):** Dependent-type contract reference for x86-64 Linux Bazel targets.

## Strict Rules (Zero Verification Theater)

- Never insert `assume `, `{:axiom}`, `sorry`, `admit`, `AXIOM`, or `kani::assume(false)` to silence a failing checker.
- Never weaken postconditions (`ensures`) or strengthen `requires` without fixing the real invariant gap.
- Run `python3 scripts/formal_verify.py --all --json-out formal/verification_receipt.json` before claiming any formal change is verified.
- Check `--audit-holes` first: any forbidden escape hatch fails the gate.
