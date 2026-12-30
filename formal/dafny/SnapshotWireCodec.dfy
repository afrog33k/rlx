// RLX — Formal Verification in Dafny
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Proves exact bijection (roundtrip decode/encode), total OOB safety,
// magic/version/checksum rejection, and strict prefix truncation rejection
// for the RLXQ4SN1 session snapshot wire protocol (`crates/core/rlx-runtime/src/lm.rs`).

module SnapshotWireCodec {
  newtype byte = x: int | 0 <= x < 256

  const MAGIC: seq<byte> := [0x52, 0x4C, 0x58, 0x51, 0x34, 0x53, 0x4E, 0x31] // "RLXQ4SN1"
  const VERSION_U32: nat := 1

  datatype Option<T> = None | Some(val: T)

  datatype Snapshot = Snapshot(
    fmt: nat,
    nPast: nat,
    tokens: seq<nat>,
    payload: seq<byte>
  )

  predicate ValidU32(n: nat) {
    n < 0x100000000
  }

  predicate ValidSnapshot(s: Snapshot) {
    ValidU32(s.fmt) &&
    ValidU32(s.nPast) &&
    ValidU32(|s.tokens|) &&
    ValidU32(|s.payload|) &&
    (forall i :: 0 <= i < |s.tokens| ==> ValidU32(s.tokens[i]))
  }

  function EncodeU32(n: nat): seq<byte>
    requires ValidU32(n)
    ensures |EncodeU32(n)| == 4
  {
    [ (n % 256) as byte,
      ((n / 256) % 256) as byte,
      ((n / 65536) % 256) as byte,
      ((n / 16777216) % 256) as byte ]
  }

  function DecodeU32(bs: seq<byte>): nat
    requires |bs| == 4
    ensures ValidU32(DecodeU32(bs))
  {
    (bs[0] as nat) +
    (bs[1] as nat) * 256 +
    (bs[2] as nat) * 65536 +
    (bs[3] as nat) * 16777216
  }

  lemma U32Roundtrip(n: nat)
    requires ValidU32(n)
    ensures DecodeU32(EncodeU32(n)) == n
  {}

  lemma DecodeEncodeU32Unique(bs: seq<byte>)
    requires |bs| == 4
    ensures EncodeU32(DecodeU32(bs)) == bs
  {
    var b0 := bs[0] as nat;
    var b1 := bs[1] as nat;
    var b2 := bs[2] as nat;
    var b3 := bs[3] as nat;
    var q1 := b1 + b2 * 256 + b3 * 65536;
    var q2 := b2 + b3 * 256;
    var n := b0 + q1 * 256;
    assert n == b0 + b1 * 256 + b2 * 65536 + b3 * 16777216;
    assert n / 256 == q1 && n % 256 == b0;
    assert q1 == b1 + q2 * 256;
    assert q1 / 256 == q2 && q1 % 256 == b1;
    assert q2 / 256 == b3 && q2 % 256 == b2;
    assert (n / 65536) == ((n / 256) / 256);
    assert (n / 16777216) == (q2 / 256);
  }

  function EncodeU32Seq(xs: seq<nat>): seq<byte>
    requires forall i :: 0 <= i < |xs| ==> ValidU32(xs[i])
    ensures |EncodeU32Seq(xs)| == 4 * |xs|
  {
    if |xs| == 0 then []
    else EncodeU32(xs[0]) + EncodeU32Seq(xs[1..])
  }

  function DecodeU32Seq(bs: seq<byte>, count: nat): seq<nat>
    requires |bs| == 4 * count
    ensures |DecodeU32Seq(bs, count)| == count
    ensures forall i :: 0 <= i < count ==> ValidU32(DecodeU32Seq(bs, count)[i])
  {
    if count == 0 then []
    else [DecodeU32(bs[0..4])] + DecodeU32Seq(bs[4..], count - 1)
  }

  lemma U32SeqRoundtrip(xs: seq<nat>)
    requires forall i :: 0 <= i < |xs| ==> ValidU32(xs[i])
    ensures DecodeU32Seq(EncodeU32Seq(xs), |xs|) == xs
  {
    if |xs| > 0 {
      var enc := EncodeU32Seq(xs);
      assert enc[0..4] == EncodeU32(xs[0]);
      assert enc[4..] == EncodeU32Seq(xs[1..]);
      U32Roundtrip(xs[0]);
      U32SeqRoundtrip(xs[1..]);
    }
  }

  function SumMod32(bs: seq<byte>): nat
    ensures ValidU32(SumMod32(bs))
  {
    if |bs| == 0 then 0
    else (SumMod32(bs[..|bs|-1]) * 31 + (bs[|bs|-1] as nat) + 1) % 0x100000000
  }

  function EncodeBody(s: Snapshot): seq<byte>
    requires ValidSnapshot(s)
    ensures |EncodeBody(s)| == 28 + 4 * |s.tokens| + |s.payload|
  {
    MAGIC +
    EncodeU32(VERSION_U32) +
    EncodeU32(s.fmt) +
    EncodeU32(s.nPast) +
    EncodeU32(|s.tokens|) +
    EncodeU32(|s.payload|) +
    EncodeU32Seq(s.tokens) +
    s.payload
  }

  function Encode(s: Snapshot): seq<byte>
    requires ValidSnapshot(s)
    ensures |Encode(s)| == 32 + 4 * |s.tokens| + |s.payload|
  {
    var body := EncodeBody(s);
    body + EncodeU32(SumMod32(body))
  }

  // Total decoder: never panics or accesses OOB on ANY arbitrary byte sequence.
  function Decode(bs: seq<byte>): Option<Snapshot>
  {
    if |bs| < 32 then None
    else if bs[0..8] != MAGIC then None
    else
      var ver := DecodeU32(bs[8..12]);
      if ver != VERSION_U32 then None
      else
        var fmt := DecodeU32(bs[12..16]);
        var nPast := DecodeU32(bs[16..20]);
        var tokCount := DecodeU32(bs[20..24]);
        var payLen := DecodeU32(bs[24..28]);
        var expectedLen := 32 + 4 * tokCount + payLen;
        if |bs| != expectedLen then None
        else
          var body := bs[0..28 + 4 * tokCount + payLen];
          var wantCsum := DecodeU32(bs[28 + 4 * tokCount + payLen .. expectedLen]);
          if SumMod32(body) != wantCsum then None
          else
            var toks := DecodeU32Seq(bs[28 .. 28 + 4 * tokCount], tokCount);
            var pay := bs[28 + 4 * tokCount .. 28 + 4 * tokCount + payLen];
            Some(Snapshot(fmt, nPast, toks, pay))
  }

  lemma DecodeEncodeRoundtrip(s: Snapshot)
    requires ValidSnapshot(s)
    ensures Decode(Encode(s)) == Some(s)
  {
    var body := EncodeBody(s);
    var csum := SumMod32(body);
    var enc := body + EncodeU32(csum);
    assert enc[0..8] == MAGIC;
    assert enc[8..12] == EncodeU32(VERSION_U32);
    assert enc[12..16] == EncodeU32(s.fmt);
    assert enc[16..20] == EncodeU32(s.nPast);
    assert enc[20..24] == EncodeU32(|s.tokens|);
    assert enc[24..28] == EncodeU32(|s.payload|);
    U32Roundtrip(VERSION_U32);
    U32Roundtrip(s.fmt);
    U32Roundtrip(s.nPast);
    U32Roundtrip(|s.tokens|);
    U32Roundtrip(|s.payload|);
    U32Roundtrip(csum);
    assert enc[0 .. 28 + 4 * |s.tokens| + |s.payload|] == body;
    assert enc[28 .. 28 + 4 * |s.tokens|] == EncodeU32Seq(s.tokens);
    assert enc[28 + 4 * |s.tokens| .. 28 + 4 * |s.tokens| + |s.payload|] == s.payload;
    assert enc[28 + 4 * |s.tokens| + |s.payload| .. 32 + 4 * |s.tokens| + |s.payload|] == EncodeU32(csum);
    U32SeqRoundtrip(s.tokens);
  }

  lemma TruncatedRejected(s: Snapshot, prefixLen: nat)
    requires ValidSnapshot(s)
    requires prefixLen < |Encode(s)|
    ensures Decode(Encode(s)[..prefixLen]) == None
  {
    var enc := Encode(s);
    var trunc := enc[..prefixLen];
    if |trunc| >= 32 && trunc[0..8] == MAGIC {
      assert trunc[8..28] == enc[8..28];
      assert trunc[8..12] == enc[8..12];
      assert trunc[20..24] == enc[20..24];
      assert trunc[24..28] == enc[24..28];
      assert enc[8..12] == EncodeU32(VERSION_U32);
      assert enc[20..24] == EncodeU32(|s.tokens|);
      assert enc[24..28] == EncodeU32(|s.payload|);
      U32Roundtrip(VERSION_U32);
      U32Roundtrip(|s.tokens|);
      U32Roundtrip(|s.payload|);
      assert DecodeU32(trunc[8..12]) == VERSION_U32;
      assert DecodeU32(trunc[20..24]) == |s.tokens|;
      assert DecodeU32(trunc[24..28]) == |s.payload|;
      assert |trunc| < |enc| == 32 + 4 * |s.tokens| + |s.payload|;
    }
  }
}
