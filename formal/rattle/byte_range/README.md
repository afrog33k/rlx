# Verified ByteRange & Bounds-Free Accessor (Rattle / AnTT Reference Crate)

Reference crate structured identically to `anthropics/rattle` (`skills/rattle/SKILL.md`,
`rattle/tests/programs/vec`):
- `src/lib.rt`: `#[total]` Rattle functions with AnTT `requires` / `ensures` contracts
- `specs/Lib.antt`: Pure AnTT specifications mirroring `crates/core/rlx-ir/src/arena_range.rs`
- `proofs/Lib.antt`: Machine-checked proofs of interval symmetry, disjointness, and slice safety

> [!NOTE]
> Per `anthropics/rattle` (`rattle/README.md`), Rattle+AnTT targets **x86-64 Linux with Bazel**
> (not macOS arm64). On macOS (`terminus` / `zeus`), the identical mathematical theorems are
> machine-checked in Dafny (`formal/dafny/ArenaRangeAndPlan.dfy`), Z3 (`formal/smt/byte_range_bv64.smt2`),
> and Kani (`crates/core/rlx-ir/src/arena_range.rs`). This folder is ready to run on an x86-64 Linux
> host (`z840`) with `@rattle` bootstrapped via `bazel build //:rlx_byte_range`.
