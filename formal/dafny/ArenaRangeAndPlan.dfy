// RLX — Formal Verification in Dafny
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Proves exact functional correctness, interval equivalence, sorted-sweep
// completeness, and memory bounds safety for:
//   - `crates/core/rlx-ir/src/arena_range.rs` (`ByteRange`)
//   - `crates/core/rlx-compile/src/plan_check.rs` (`HasLiveOverlapSorted`)
//   - `crates/backends/rlx-metal/src/arena.rs` (`copy_node_f32_range_from`)

module ArenaRangeAndPlan {
  datatype ByteRange = ByteRange(off: nat, len: nat)

  ghost predicate InRange(x: nat, r: ByteRange) {
    r.off <= x < r.off + r.len
  }

  function End(r: ByteRange): nat {
    r.off + r.len
  }

  predicate Overlaps(a: ByteRange, b: ByteRange) {
    a.len > 0 && b.len > 0 && a.off < End(b) && b.off < End(a)
  }

  lemma OverlapsSymmetric(a: ByteRange, b: ByteRange)
    ensures Overlaps(a, b) <==> Overlaps(b, a)
  {}

  lemma ZeroLenOverlapsNothing(a: ByteRange, b: ByteRange)
    requires a.len == 0 || b.len == 0
    ensures !Overlaps(a, b)
  {}

  lemma AbuttingDisjoint(off: nat, len1: nat, len2: nat)
    ensures !Overlaps(ByteRange(off, len1), ByteRange(off + len1, len2))
  {}

  lemma ContainmentOverlaps(outer: ByteRange, inner: ByteRange)
    requires inner.len > 0
    requires outer.off <= inner.off && End(inner) <= End(outer)
    ensures Overlaps(outer, inner)
  {}

  lemma OverlapsIffCommonByte(a: ByteRange, b: ByteRange)
    ensures Overlaps(a, b) <==> exists x: nat :: InRange(x, a) && InRange(x, b)
  {
    if Overlaps(a, b) {
      var w: nat := if a.off >= b.off then a.off else b.off;
      assert InRange(w, a) && InRange(w, b);
    }
  }

  // --- Sorted Live-Interval Sweep (plan_check.rs:288-305) ---

  datatype LiveSlot = LiveSlot(range: ByteRange, birth: nat, death: nat)

  predicate SortedByOff(slots: seq<LiveSlot>) {
    forall i, j :: 0 <= i < j < |slots| ==> slots[i].range.off <= slots[j].range.off
  }

  predicate LiveDisjoint(a: LiveSlot, b: LiveSlot) {
    a.death < b.birth || b.death < a.birth
  }

  predicate Conflict(a: LiveSlot, b: LiveSlot) {
    Overlaps(a.range, b.range) && !LiveDisjoint(a, b)
  }

  ghost predicate HasConflictUpTo(slots: seq<LiveSlot>, maxI: nat, maxJ: nat)
    requires maxI <= |slots|
  {
    exists p, q ::
      0 <= p < maxI && p < q < (if p + 1 < maxI then |slots| else maxJ) &&
      q < |slots| && Conflict(slots[p], slots[q])
  }

  // Soundness & Completeness of the early-break sorted sweep in `plan_check::check_plan`:
  // breaking out of the inner loop when `slots[j].range.off >= End(slots[i].range)`
  // never misses any overlap for sorted slots.
  method HasLiveOverlapSorted(slots: seq<LiveSlot>) returns (found: bool)
    requires SortedByOff(slots)
    ensures found <==> exists p, q :: 0 <= p < q < |slots| && Conflict(slots[p], slots[q])
  {
    var i := 0;
    while i < |slots|
      invariant 0 <= i <= |slots|
      invariant !(exists p, q :: 0 <= p < i && p < q < |slots| && Conflict(slots[p], slots[q]))
    {
      var j := i + 1;
      while j < |slots|
        invariant i + 1 <= j <= |slots|
        invariant !(exists q :: i < q < j && Conflict(slots[i], slots[q]))
      {
        if slots[j].range.off >= End(slots[i].range) {
          assert forall k :: j <= k < |slots| ==>
            slots[k].range.off >= slots[j].range.off >= End(slots[i].range);
          assert forall k :: j <= k < |slots| ==> !Overlaps(slots[i].range, slots[k].range);
          break;
        }
        if Overlaps(slots[i].range, slots[j].range) && !LiveDisjoint(slots[i], slots[j]) {
          return true;
        }
        j := j + 1;
      }
      i := i + 1;
    }
    return false;
  }

  // --- Safe Cross-Arena Element Copy (arena.rs: copy_node_f32_range_from) ---

  method SafeArenaCopyRange(
    arenaDst: seq<int>, dstOff: nat, dstCap: nat, dstElem: nat,
    arenaSrc: seq<int>, srcOff: nat, srcCap: nat, srcElem: nat,
    n: nat
  ) returns (out: seq<int>)
    requires dstOff + dstCap <= |arenaDst|
    requires srcOff + srcCap <= |arenaSrc|
    requires dstElem + n <= dstCap
    requires srcElem + n <= srcCap
    ensures |out| == |arenaDst|
    ensures out[dstOff + dstElem .. dstOff + dstElem + n] == arenaSrc[srcOff + srcElem .. srcOff + srcElem + n]
    ensures out[..dstOff + dstElem] == arenaDst[..dstOff + dstElem]
    ensures out[dstOff + dstElem + n..] == arenaDst[dstOff + dstElem + n..]
  {
    var dstBase := dstOff + dstElem;
    var srcBase := srcOff + srcElem;
    out := arenaDst;
    var k := 0;
    while k < n
      invariant 0 <= k <= n
      invariant |out| == |arenaDst|
      invariant out[dstBase .. dstBase + k] == arenaSrc[srcBase .. srcBase + k]
      invariant out[..dstBase] == arenaDst[..dstBase]
      invariant out[dstBase + k..] == arenaDst[dstBase + k..]
    {
      var prev := out[dstBase .. dstBase + k];
      out := out[dstBase + k := arenaSrc[srcBase + k]];
      assert out[dstBase .. dstBase + k + 1] == prev + [arenaSrc[srcBase + k]];
      assert arenaSrc[srcBase .. srcBase + k + 1] == arenaSrc[srcBase .. srcBase + k] + [arenaSrc[srcBase + k]];
      k := k + 1;
    }
  }
}
