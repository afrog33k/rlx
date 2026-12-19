# Formal Verification Matrix for RLX

RLX combines six complementary formal verification and dynamic UB-checking layers, adopting
Anthropic Rattle's (`anthropics/rattle`) **explicit Threat Model / TCB**, **zero-hole /
zero-axiom**, and **contract-first** discipline.

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the exact Trusted Computing Base (TCB), scope
boundaries, and forbidden escape hatches, and [`../skills/rlx-formal-verify/SKILL.md`](../skills/rlx-formal-verify/SKILL.md)
for the agent workflow.

---

## Proof & Verification Matrix

| Layer | Verifier | Artifact / Harness | Target RLX Code | Proved Properties |
|---|---|---|---|---|
| **TLA+ Model Checking** | `tlc2.TLC` (`tla2tools.jar`) | `formal/tla/PipelineParallel.tla` | `crates/core/rlx-distributed/src/pipeline.rs` | `RoleAgreement`, `TokenLockstepAgreement`, `NoUseAfterTeardown`, `HealthyTerminationAgreement`, temporal `EventualCompletion` (478 states, 219 distinct) |
| **TLA+ Model Checking** | `tlc2.TLC` (`tla2tools.jar`) | `formal/tla/DisaggPrefillDecode.tla` | `crates/core/rlx-runtime/src/lm.rs`, `rlx-dflash/src/runner.rs` | `SnapshotIntegrity` (corrupt wire rejection), `RollingWindowCorrespondence` across wrap + export/restore, `SpeculativeGreedyEquivalence`, temporal `Liveness` (41 states, 28 distinct) |
| **TLA+ Model Checking** | `tlc2.TLC` (`tla2tools.jar`) | `formal/tla/ArenaScheduleSafety.tla` | `crates/core/rlx-compile/src/plan_check.rs`, `crates/backends/rlx-metal/src/icb.rs` | `TopologicalSoundness`, `NoOutOfArena`, `NoReadAfterOverwrite`, `IcbFenceHazardFreedom`, temporal `EventualAllScheduled` (436 states, 122 distinct) |
| **Dafny Deductive Proofs** | `dafny verify` 4.11 + Z3 | `formal/dafny/ArenaRangeAndPlan.dfy` | `arena_range.rs`, `plan_check.rs`, `metal/arena.rs` | Interval lemmas, `OverlapsIffCommonByte`, `HasLiveOverlapSorted` sorted-sweep soundness+completeness, `SafeArenaCopyRange` bounds/untouched bytes (13 obligations) |
| **Dafny Deductive Proofs** | `dafny verify` 4.11 + Z3 | `formal/dafny/RollingRingAndPager.dfy` | `rlx-dflash/src/runner.rs`, `rlx-distributed/src/paging.rs` | `WriteRingSlice` modular two-slice bijection & untouched-slot preservation, export/restore live window, `ExpertPager` LRU budget & slicing (111 obligations) |
| **Dafny Deductive Proofs** | `dafny verify` 4.11 + Z3 | `formal/dafny/SnapshotWireCodec.dfy` | `crates/core/rlx-runtime/src/lm.rs` (`RLXQ4SN1`) | Total non-panicking `Decode`, `DecodeEncodeRoundtrip`, `DecodeEncodeU32Unique`, `TruncatedRejected` (22 obligations) |
| **Z3 64-bit Universal Proofs** | `z3` 5.5 (`QF_BV`, `QF_LIA`, `NIA`) | `formal/smt/byte_range_bv64.smt2` | `crates/core/rlx-ir/src/arena_range.rs` | Universal over all $2^{64}$ `usize` values: commutativity, zero-length emptiness, witness equivalence, saturating monotonicity (5/5 `unsat`) |
| **Z3 64-bit Universal Proofs** | `z3` 5.5 (`QF_LIA`) | `formal/smt/arena_copy_bv64.smt2` | `crates/backends/rlx-metal/src/arena.rs`, `backend/mod.rs` | Universal 64-bit no-overflow scaling & read/write bounds inside arena (2/2 `unsat`) |
| **Z3 64-bit Universal Proofs** | `z3` 5.5 (`NIA`) | `formal/smt/ring_slice_bv64.smt2` | `rlx-dflash/src/runner.rs` | Universal 64-bit two-slice modulo partition `[0, ring_cap)` equivalence (3/3 `unsat`) |
| **Rust Bounded Model Checking** | `cargo kani` 0.68 + CBMC 6.11 | `crates/core/rlx-ir/src/arena_range.rs`, `bytes.rs`, `rlx-compile/src/plan_check.rs` | Compiled Rust MIR directly | 8 `#[kani::proof]` harnesses (`6` in `rlx-ir`, `2` in `rlx-compile`): panic-freedom, overflow-freedom, symmetry, alignment-skewed decoding (`VERIFICATION:- SUCCESSFUL`) |
| **Rust Undefined Behavior** | `cargo +nightly miri test` | `rlx-ir` (`bytes`, `arena_range`, `lowp_codec`), `rlx-runtime` (`lm::snapshot_wire_tests`) | Direct Rust execution under Stacked/Tree Borrows | 26 Miri unit tests across 5 targets with zero memory/aliasing/provenance UB |
| **Rattle + AnTT Reference** | `@rattle` (x86-64 Linux Bazel) | `formal/rattle/byte_range/` | `crates/core/rlx-ir/src/arena_range.rs` | Dependent-type `#[total]` contracts + AnTT specs & proofs mirroring `anthropics/rattle` (`x86_64-linux` reference) |

---

## Defects Surfaced & Fixed During Formal Verification

1. **Fault-Path Teardown Deadlock (`PipelineParallel.tla`):** TLC found a concrete deadlock when `Last` timed out (`RecvTimeout`) while `First` was waiting in `SentHidden` for `ConsumeBroadcast`: `EnterBarrier` had only permitted `Done | Faulted | Idle` ranks, stranding `SentHidden`/`GotLogits` ranks. Fixed `EnterBarrier` to admit waiting ranks on `faulted = TRUE`.
2. **Unchecked `offset + size` Addition (`crates/core/rlx-compile/src/plan_check.rs`):** Replaced raw `slot.offset + slot.size` in `overlaps()`, `OutOfArena` detection, and sorted-scan early-exit with `checked_add` / `saturating_add` so adversarial or malformed `BufferSlot` inputs can never wrap or panic.
3. **Wire Header Size Discrepancy Caught by Dafny (`SnapshotWireCodec.dfy`):** Dafny caught a 4-byte header-length constant mismatch (`24` vs `28` bytes for `8B MAGIC + 5×u32` before payload/checksum) during `EncodeBody` postcondition proving.
4. **Symbolic `Vec<u8>` Alignment Assumption (`crates/core/rlx-ir/src/bytes.rs`):** Miri flagged that `decode_le_borrows_when_aligned_and_copies_when_not` assumed a heap `Vec<u8>` has `align >= 4` (which only holds in Rust's Abstract Machine for explicitly over-aligned storage such as `AlignedBytes`). Updated the test to assert `Cow::Borrowed` unconditionally on `AlignedBytes` and gate allocator-alignment `Vec<u8>` under `#[cfg(not(miri))]`.

---

## Running the Gates

```bash
just verify-formal                 # Zero-hole audit + TLA+ + Dafny + Z3 + Kani + Miri -> formal/verification_receipt.json
just verify-tla                    # TLA+ TLC model checker only
just verify-dafny                  # Dafny verification only
just verify-smt                    # Z3 SMT-LIB2 proofs only
just verify-kani                   # Kani CBMC harnesses only
just verify-miri                   # Miri UB checks only
```
