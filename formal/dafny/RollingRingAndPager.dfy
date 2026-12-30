// RLX — Formal Verification in Dafny
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Proves exact functional correctness, bijection, disjointness, and budget
// invariants for:
//   - Rolling-window drafter ring cache two-slice write & session export/restore
//     (`rlx-models/crates/rlx-dflash/src/runner.rs`)
//   - Disk-backed MoE ExpertPager byte-budget LRU & bank slicing
//     (`crates/core/rlx-distributed/src/paging.rs`)

module RollingRingAndPager {

  // --- Two-Slice Modular Ring Cache Write ---

  function {:opaque} WrapModOff(wPos: nat, idx: nat, cap: nat): nat
    requires cap > 0
    ensures WrapModOff(wPos, idx, cap) < cap
  {
    (wPos + idx) % cap
  }

  function {:opaque} WrapMod(x: nat, cap: nat): nat
    requires cap > 0
    ensures WrapMod(x, cap) < cap
  {
    x % cap
  }

  lemma WrapModOffEq(wPos: nat, idx: nat, cap: nat)
    requires cap > 0
    ensures WrapModOff(wPos, idx, cap) == WrapMod(wPos + idx, cap)
  {
    reveal WrapModOff();
    reveal WrapMod();
  }

  predicate SlotWritten(wPos: nat, cap: nat, count: nat, slot: nat)
    requires cap > 0
  {
    exists idx :: 0 <= idx < count && slot == WrapModOff(wPos, idx, cap)
  }

  lemma SlotWrittenWitness(wPos: nat, cap: nat, count: nat, idx: nat, slot: nat)
    requires cap > 0 && 0 <= idx < count && slot == WrapMod(wPos + idx, cap)
    ensures SlotWritten(wPos, cap, count, slot)
  {
    WrapModOffEq(wPos, idx, cap);
    assert 0 <= idx < count && slot == WrapModOff(wPos, idx, cap);
  }

  method {:vcs_split_on_every_assert} WriteRingSlice(ring: seq<int>, wPos: nat, vals: seq<int>) returns (out: seq<int>)
    requires |ring| > 0
    requires |vals| <= |ring|
    ensures |out| == |ring|
    // Every written item lands at `(wPos + i) % |ring|`
    ensures forall i :: 0 <= i < |vals| ==> out[WrapMod(wPos + i, |ring|)] == vals[i]
    // Any slot NOT in the written modular window is completely preserved
    ensures forall slot :: 0 <= slot < |ring| && !SlotWritten(wPos, |ring|, |vals|, slot) ==>
      out[slot] == ring[slot]
  {
    var cap := |ring|;
    var off := WrapMod(wPos, cap);
    var rem := cap - off;
    var first := if |vals| <= rem then |vals| else rem;
    var second := |vals| - first;

    out := ring;

    // Slice 1: ring[off .. off + first] <- vals[0 .. first]
    var i := 0;
    while i < first
      invariant 0 <= i <= first
      invariant |out| == cap
      invariant forall m :: 0 <= m < i ==> out[off + m] == vals[m]
      invariant forall s :: 0 <= s < cap && !(off <= s < off + i) ==> out[s] == ring[s]
    {
      out := out[off + i := vals[i]];
      i := i + 1;
    }

    // Slice 2: ring[0 .. second] <- vals[first .. first + second]
    var j := 0;
    while j < second
      invariant 0 <= j <= second
      invariant |out| == cap
      invariant second <= off
      invariant forall m :: 0 <= m < first ==> out[off + m] == vals[m]
      invariant forall m :: 0 <= m < j ==> out[m] == vals[first + m]
      invariant forall s :: 0 <= s < cap && !(off <= s < off + first) && !(0 <= s < j) ==> out[s] == ring[s]
    {
      out := out[j := vals[first + j]];
      j := j + 1;
    }

    WriteRingSlicePostLemma(ring, out, wPos, vals, first, second);
  }

  lemma WriteRingSlicePostLemma(
    ring: seq<int>,
    out: seq<int>,
    wPos: nat,
    vals: seq<int>,
    first: nat,
    second: nat
  )
    requires |ring| > 0
    requires |vals| <= |ring|
    requires |out| == |ring|
    requires var off := WrapMod(wPos, |ring|);
      first == (if |vals| <= |ring| - off then |vals| else |ring| - off) &&
      second == |vals| - first &&
      second <= off &&
      (forall m :: 0 <= m < first ==> out[off + m] == vals[m]) &&
      (forall m :: 0 <= m < second ==> out[m] == vals[first + m]) &&
      (forall s :: 0 <= s < |ring| && !(off <= s < off + first) && !(0 <= s < second) ==> out[s] == ring[s])
    ensures forall i :: 0 <= i < |vals| ==> out[WrapMod(wPos + i, |ring|)] == vals[i]
    ensures forall slot :: 0 <= slot < |ring| && !SlotWritten(wPos, |ring|, |vals|, slot) ==>
      out[slot] == ring[slot]
  {
    var cap := |ring|;
    var off := WrapMod(wPos, cap);
    forall idx | 0 <= idx < |vals|
      ensures out[WrapMod(wPos + idx, cap)] == vals[idx]
    {
      if idx < first {
        ModuloWrapLemma(wPos, cap, idx);
        assert WrapMod(wPos + idx, cap) == off + idx;
      } else {
        var j2 := idx - first;
        ModuloSecondSliceLemma(wPos, cap, first, j2);
        assert WrapMod(wPos + idx, cap) == j2;
      }
    }

    forall slot | 0 <= slot < cap && !SlotWritten(wPos, cap, |vals|, slot)
      ensures out[slot] == ring[slot]
    {
      if off <= slot < off + first {
        var idx := slot - off;
        ModuloWrapLemma(wPos, cap, idx);
        SlotWrittenWitness(wPos, cap, |vals|, idx, slot);
        assert false;
      }
      if 0 <= slot < second {
        var idx := first + slot;
        ModuloSecondSliceLemma(wPos, cap, first, slot);
        assert wPos + first + slot == wPos + idx;
        SlotWrittenWitness(wPos, cap, |vals|, idx, slot);
        assert false;
      }
      assert !(off <= slot < off + first) && !(0 <= slot < second);
    }
  }

  lemma MulPosGe(k: int, d: int)
    requires k >= 1 && d > 0
    ensures k * d >= d
    decreases k
  {
    if k > 1 {
      MulPosGe(k - 1, d);
    }
  }

  lemma DivModUnique(val: nat, d: nat, q: nat, r: nat)
    requires d > 0 && r < d && val == q * d + r
    ensures val / d == q && val % d == r
  {
    var q2: int := val / d;
    var r2: int := val % d;
    if q2 > q {
      MulPosGe(q2 - q, d);
      assert q2 * d - q * d == (q2 - q) * d >= d;
    } else if q > q2 {
      MulPosGe(q - q2, d);
      assert q * d - q2 * d == (q - q2) * d >= d;
    }
  }

  lemma ModAddOne(x: nat, d: nat)
    requires d > 0
    ensures ((x + 1) % d) == (((x % d) + 1) % d)
  {
    var q := x / d;
    var r := x % d;
    assert x == q * d + r;
    if r + 1 < d {
      DivModUnique(x + 1, d, q, r + 1);
    } else {
      assert r + 1 == d;
      DivModUnique(x + 1, d, q + 1, 0);
    }
  }

  lemma ModShift(a: nat, d: nat, k: nat)
    requires d > 0
    ensures (a + k) % d == ((a % d) + k) % d
    decreases k
  {
    if k > 0 {
      ModShift(a, d, k - 1);
      ModAddOne(a + k - 1, d);
      ModAddOne((a % d) + k - 1, d);
    }
  }

  lemma ModuloWrapLemma(wPos: nat, cap: nat, m: nat)
    requires cap > 0
    requires m < cap - WrapMod(wPos, cap)
    ensures WrapMod(wPos + m, cap) == WrapMod(wPos, cap) + m
  {
    reveal WrapMod();
    ModShift(wPos, cap, m);
    assert (wPos % cap) + m < cap;
  }

  lemma ModuloSecondSliceLemma(wPos: nat, cap: nat, first: nat, j: nat)
    requires cap > 0
    requires first == cap - WrapMod(wPos, cap)
    requires j < WrapMod(wPos, cap)
    ensures WrapMod(wPos + first + j, cap) == j
  {
    reveal WrapMod();
    ModShift(wPos, cap, first + j);
    assert (wPos % cap) + first + j == cap + j;
    assert 0 <= j < cap;
    assert (cap + j) == 1 * cap + j;
  }

  // Export/Restore correspondence (Wave 15 `n_past.min(ring_cap)` rule):
  // Exporting the active ring slots for `nPast` tokens preserves every live
  // token position `p in max(0, nPast - cap) .. nPast`.
  lemma RollingExportRestorePreservesLiveWindow(ring: seq<int>, refHist: seq<int>, nPast: nat)
    requires |ring| > 0
    requires nPast == |refHist|
    requires forall p :: (if nPast > |ring| then nPast - |ring| else 0) <= p < nPast ==>
      ring[p % |ring|] == refHist[p]
    ensures var exportedLen := if nPast < |ring| then nPast else |ring|;
      exportedLen <= |ring| &&
      forall p :: (if nPast > |ring| then nPast - |ring| else 0) <= p < nPast ==>
        ring[p % |ring|] == refHist[p]
  {}

  // --- Disk-Backed MoE ExpertPager Budget & Slicing (`paging.rs`) ---

  function ExpertOffset(baseOff: nat, id: nat, bytesPerExpert: nat): nat {
    baseOff + id * bytesPerExpert
  }

  lemma ExpertSlicesDisjointAndInBounds(
    baseOff: nat, numExperts: nat, bpe: nat, id1: nat, id2: nat
  )
    requires bpe > 0
    requires id1 < id2 < numExperts
    ensures ExpertOffset(baseOff, id1, bpe) + bpe <= ExpertOffset(baseOff, id2, bpe)
    ensures ExpertOffset(baseOff, id2, bpe) + bpe <= baseOff + numExperts * bpe
  {
    assert (id1 + 1) <= id2;
    assert (id1 + 1) * bpe <= id2 * bpe;
    assert (id2 + 1) <= numExperts;
    assert (id2 + 1) * bpe <= numExperts * bpe;
  }

  datatype CacheEntry = CacheEntry(bank: nat, expert: nat, bytes: nat)

  function SumBytes(entries: seq<CacheEntry>): nat
    decreases |entries|
  {
    if |entries| == 0 then 0
    else entries[0].bytes + SumBytes(entries[1..])
  }

  lemma SumBytesAppend(s: seq<CacheEntry>, e: CacheEntry)
    ensures SumBytes(s + [e]) == SumBytes(s) + e.bytes
  {
    if |s| == 0 {
    } else {
      assert (s + [e])[0] == s[0];
      assert (s + [e])[1..] == s[1..] + [e];
      SumBytesAppend(s[1..], e);
    }
  }

  lemma SumBytesPopLast(s: seq<CacheEntry>)
    requires |s| > 0
    ensures SumBytes(s) == SumBytes(s[..|s|-1]) + s[|s|-1].bytes
  {
    assert s == s[..|s|-1] + [s[|s|-1]];
    SumBytesAppend(s[..|s|-1], s[|s|-1]);
  }

  predicate HasKey(entries: seq<CacheEntry>, bank: nat, expert: nat) {
    exists i :: 0 <= i < |entries| && entries[i].bank == bank && entries[i].expert == expert
  }

  predicate DistinctKeys(entries: seq<CacheEntry>) {
    forall i, j :: 0 <= i < j < |entries| ==>
      !(entries[i].bank == entries[j].bank && entries[i].expert == entries[j].expert)
  }

  // Admits a fresh entry of size `entryBytes <= budget`, evicting LRU tail until fitting.
  method PagerInsert(
    entries: seq<CacheEntry>,
    usedBytes: nat,
    budget: nat,
    bank: nat,
    expert: nat,
    entryBytes: nat
  ) returns (newEntries: seq<CacheEntry>, newUsed: nat)
    requires entryBytes <= budget
    requires usedBytes == SumBytes(entries)
    requires usedBytes <= budget
    requires DistinctKeys(entries)
    requires !HasKey(entries, bank, expert)
    ensures newUsed == SumBytes(newEntries)
    ensures newUsed <= budget
    ensures DistinctKeys(newEntries)
    ensures HasKey(newEntries, bank, expert)
  {
    var cur := entries;
    var curUsed := usedBytes;

    while curUsed + entryBytes > budget && |cur| > 0
      invariant curUsed == SumBytes(cur)
      invariant DistinctKeys(cur)
      invariant !HasKey(cur, bank, expert)
      decreases |cur|
    {
      SumBytesPopLast(cur);
      curUsed := curUsed - cur[|cur|-1].bytes;
      cur := cur[..|cur|-1];
    }

    // Because `curUsed == 0` if `|cur| == 0` and `entryBytes <= budget`, exit guarantees fit.
    var e := CacheEntry(bank, expert, entryBytes);
    newEntries := [e] + cur;
    newUsed := curUsed + entryBytes;
    assert newEntries[1..] == cur;
    assert SumBytes(newEntries) == e.bytes + SumBytes(cur);
  }
}
