# RLX Formal Verification Threat Model & Trusted Computing Base

Modeled after Anthropic Rattle's `THREAT_MODEL.md` discipline: **explicit claims,
explicit Trusted Computing Base (TCB), zero hidden axioms, and machine-checked gates.**

> [!WARNING]
> Only properties verified by an active checker in `scripts/formal_verify.py` carry a
> formal guarantee. Code outside verified specs (including Metal MSL / ROCm HIP / CUDA
> kernels and FFI drivers) is covered only by differential parity tests and hardware gates,
> not mathematical proof.

---

## 1. What Each Formal Layer Guarantees

| Layer | Verifier | Scope Covered | Mathematical Guarantee |
|---|---|---|---|
| **Protocol & Concurrency** | TLA+ (`tlc2.TLC`) | `PipelineParallel`, `DisaggPrefillDecode`, `ArenaScheduleSafety` | Exhaustive BFS exploration of interleavings, timeout faults, corrupt frames, wrap-around, and ICB barriers: invariant preservation + temporal liveness (`<>[]`). |
| **Functional Correctness** | Dafny (`dafny verify` + Z3) | `ArenaRangeAndPlan`, `RollingRingAndPager`, `SnapshotWireCodec` | Total termination (`decreases`), sorted-sweep overlap completeness, cross-arena slice preservation, ring write bijection, LRU byte budget, and exact wire roundtrip + truncation rejection. |
| **Universal 64-bit Arithmetic** | Z3 (`QF_BV` & `NIA`) | `byte_range_bv64`, `arena_copy_bv64`, `ring_slice_bv64` | Universal validity (`unsat` on negation) across all $2^{64}$ `usize` values for overflow-safe saturation, byte scaling, and modular two-slice indexing. |
| **Bounded Model Checking (Rust)** | Kani (`cargo kani` + CBMC) | `rlx-ir` (`arena_range`, `bytes`) & `rlx-compile` (`plan_check`) | Bit-precise symbolic verification directly over compiled Rust MIR: panic-freedom, integer-overflow freedom, and alignment-invariant unaligned decoding. |
| **Memory & Aliasing UB** | Miri (`cargo +nightly miri test`) | `rlx-ir` (`bytes`, `arena_range`, `lowp_codec`), `rlx-runtime` (`lm::snapshot_wire_tests`) | Stacked/Tree Borrows provenance soundness, alignment checks (`align_offset`, `from_raw_parts`), strict initialization, zero use-after-free. |
| **Dependent Types (Reference)** | Rattle + AnTT (`formal/rattle/byte_range`) | `ByteRange` + bounds-checked slice accessors | Specification-to-x86-64-Linux target reference module following `anthropics/rattle`; requires x86-64 Linux + Bazel Rattle bootstrap (tracked separately, not run on macOS arm64). |

---

## 2. Trusted Computing Base (TCB)

To trust a green run of `python3 scripts/formal_verify.py --all`, you must trust:

1. **Verifiers & Solvers:**
   - Java runtime (`openjdk`) + `tla2tools.jar` (`tlc2.TLC`)
   - `dafny` 4.11 + `dotnet@8` + Boogie + `z3`
   - `cargo-kani` + CBMC + MiniSat/CaDiCaL
   - `cargo +nightly miri` interpreter
2. **Model-to-Code Correspondence (TLA+ & Dafny):**
   - TLA+ modules (`formal/tla/*.tla`) and Dafny modules (`formal/dafny/*.dfy`) abstract the
     corresponding Rust modules (`pipeline.rs`, `lm.rs`, `runner.rs`, `plan_check.rs`,
     `arena_range.rs`, `paging.rs`, `arena.rs`). Discrepancies introduced in future Rust edits
     require co-updating the specs (unlike Kani and Miri, which execute directly on Rust code).
3. **Environment & Hardware Outside Scope:**
   - GPU compute kernels (MSL `.msl`, HIP `.hip`, CUDA `.cu`), Apple Metal driver / AMDGPU
     firmware, RDMA verbs kernel driver (`thunderbolt_ibverbs` / `mlx5_ib`), and physical RAM ECC.

---

## 3. Known Gaps & Non-Guarantees

- **GPU kernel arithmetic & race conditions:** `formal/tla/ArenaScheduleSafety.tla` models
  segment-level ICB barriers, not thread-group shared memory barriers inside MSL/HIP kernels.
- **IEEE-754 floating-point rounding:** Z3/Dafny proofs verify integer offsets, indices, wire framing,
  and raw bit patterns (`u32`/`f32::to_bits`), not transcendental / quantization ULP error bounds.
- **Termination outside proved methods:** While Dafny proves `decreases` termination for all
  modelled algorithms, general Rust async event loops (`rlx-openai`, `rlx-distributed` sockets)
  rely on explicit timeouts (`StepOptions.timeout`) modeled in `PipelineParallel.tla`.

---

## 4. Strict Zero-Escape-Hatch Policy

Mirrored from `rattle/docs/THREAT_MODEL.md` and `skills/rattle/SKILL.md`:

- **Forbidden tokens:** `assume `, `{:axiom}`, `sorry`, `admit`, `AXIOM`, `unchecked_assume`,
  `kani::assume(false)` inside `formal/` or `#[cfg(kani)]` blocks.
- **Mechanical gate:** `python3 scripts/formal_verify.py --audit-holes` scans every formal
  specification, SMT script, and Kani harness before verification and exits non-zero if any
  hole or unapproved assumption appears.
- **Contract integrity:** Never fix a failing verification by weakening `ensures` / invariants or
  adding unrealistic preconditions; fix the underlying code or strengthen the invariant.
