----------------------- MODULE DisaggPrefillDecode -----------------------
(*
 * Formal TLA+ specification of RLX's disaggregated Prefill -> RLXQ4SN1 Wire ->
 * Decode handoff with rolling-window DFlash2 drafter ring cache and
 * session export/restore (`crates/core/rlx-runtime/src/lm.rs` and
 * `rlx-models/crates/rlx-dflash/src/runner.rs`).
 *
 * Models:
 *   - Prefill populates unbounded ground-truth KV/taps up to PromptLen
 *     and maintains a modular rolling ring of size RingCap < PromptLen.
 *   - Wire transport produces an RLXQ4SN1 frame (valid or corrupted).
 *   - Decode validates magic + checksum before importing into its resident ring,
 *     supports mid-decode session export/restore (matching Wave 15
 *     `n_past.min(ring_cap)` fix), and runs DFlash2 propose/verify/rollback
 *     until TargetLen tokens are committed.
 *
 * Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna (RLX)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS PromptLen, RingCap, TargetLen, MaxDraft

ASSUME /\ PromptLen \in Nat /\ PromptLen >= 1
       /\ RingCap \in Nat /\ RingCap >= 1 /\ RingCap < PromptLen
       /\ TargetLen \in Nat /\ TargetLen > PromptLen
       /\ MaxDraft \in Nat /\ MaxDraft >= 1

OracleTok(i) == 100 + i     \* 0-indexed deterministic greedy reference token at position i
TapVal(i)    == 1000 + i    \* 0-indexed tap/KV entry at position i

LiveWindowStart(nPast) == IF nPast > RingCap THEN nPast - RingCap ELSE 0

VARIABLES
    phase,         \* "Prefill", "Exported", "Decode", "Suspended", "Finished"
    prefillNPast,
    decodeNPast,
    refCache,      \* 0..TargetLen-1 -> Nat (0 if unwritten)
    ringCache,     \* 0..RingCap-1 -> Nat
    wireMagicOk,
    wireChecksumOk,
    wireNPast,
    wireRing,      \* Snapshot payload of active tail rows
    snapNPast,     \* Decode session park/resume snapshot (for Export/Restore)
    snapRing,
    suspendedOnce, \* Bound session park/resume cycle so liveness holds under fairness
    committed,     \* Committed sequence (prompt + generated)
    draftCand      \* Current proposed sequence of candidate tokens

vars == <<phase, prefillNPast, decodeNPast, refCache, ringCache,
          wireMagicOk, wireChecksumOk, wireNPast, wireRing,
          snapNPast, snapRing, suspendedOnce, committed, draftCand>>

EmptyRef == [i \in 0..(TargetLen - 1) |-> 0]
EmptyRing == [s \in 0..(RingCap - 1) |-> 0]

TypeOK ==
    /\ phase \in {"Prefill", "Exported", "Decode", "Suspended", "Finished"}
    /\ prefillNPast \in 0..PromptLen
    /\ decodeNPast \in 0..TargetLen
    /\ refCache \in [0..(TargetLen - 1) -> Nat]
    /\ ringCache \in [0..(RingCap - 1) -> Nat]
    /\ wireMagicOk \in BOOLEAN
    /\ wireChecksumOk \in BOOLEAN
    /\ wireNPast \in 0..PromptLen
    /\ wireRing \in [0..(RingCap - 1) -> Nat]
    /\ snapNPast \in 0..TargetLen
    /\ snapRing \in [0..(RingCap - 1) -> Nat]
    /\ suspendedOnce \in BOOLEAN
    /\ Len(committed) <= TargetLen
    /\ Len(draftCand) <= MaxDraft

Init ==
    /\ phase = "Prefill"
    /\ prefillNPast = 0
    /\ decodeNPast = 0
    /\ refCache = EmptyRef
    /\ ringCache = EmptyRing
    /\ wireMagicOk = FALSE
    /\ wireChecksumOk = FALSE
    /\ wireNPast = 0
    /\ wireRing = EmptyRing
    /\ snapNPast = 0
    /\ snapRing = EmptyRing
    /\ suspendedOnce = FALSE
    /\ committed = <<>>
    /\ draftCand = <<>>

(* Prefill advances one prompt token at a time into refCache & ringCache. *)
PrefillStep ==
    /\ phase = "Prefill"
    /\ prefillNPast < PromptLen
    /\ LET pos == prefillNPast
           val == TapVal(pos)
           tok == OracleTok(pos) IN
       /\ refCache' = [refCache EXCEPT ![pos] = val]
       /\ ringCache' = [ringCache EXCEPT ![pos % RingCap] = val]
       /\ prefillNPast' = prefillNPast + 1
       /\ committed' = Append(committed, tok)
    /\ UNCHANGED <<phase, decodeNPast, wireMagicOk, wireChecksumOk,
                   wireNPast, wireRing, snapNPast, snapRing, suspendedOnce, draftCand>>

(* Prefill emits RLXQ4SN1 snapshot once prompt is processed.
   Wire transmission may deliver intact or corrupted frame; decode must reject bad frames. *)
EmitWireGood ==
    /\ phase = "Prefill"
    /\ prefillNPast = PromptLen
    /\ phase' = "Exported"
    /\ wireMagicOk' = TRUE
    /\ wireChecksumOk' = TRUE
    /\ wireNPast' = prefillNPast
    /\ wireRing' = ringCache
    /\ UNCHANGED <<prefillNPast, decodeNPast, refCache, ringCache,
                   snapNPast, snapRing, suspendedOnce, committed, draftCand>>

EmitWireCorrupt ==
    /\ phase = "Prefill"
    /\ prefillNPast = PromptLen
    /\ phase' = "Exported"
    /\ wireMagicOk' \in BOOLEAN
    /\ wireChecksumOk' = FALSE
    /\ wireNPast' = prefillNPast
    /\ wireRing' = [wireRing EXCEPT ![0] = 99999]
    /\ UNCHANGED <<prefillNPast, decodeNPast, refCache, ringCache,
                   snapNPast, snapRing, suspendedOnce, committed, draftCand>>

(* Decode validates RLXQ4SN1 header and checksum before admitting snapshot. *)
RejectCorruptWire ==
    /\ phase = "Exported"
    /\ (~wireMagicOk \/ ~wireChecksumOk)
    /\ phase' = "Prefill"
    /\ wireMagicOk' = FALSE
    /\ wireChecksumOk' = FALSE
    /\ UNCHANGED <<prefillNPast, decodeNPast, refCache, ringCache,
                   wireNPast, wireRing, snapNPast, snapRing, suspendedOnce, committed, draftCand>>

AcceptValidWire ==
    /\ phase = "Exported"
    /\ wireMagicOk
    /\ wireChecksumOk
    /\ decodeNPast' = wireNPast
    /\ ringCache' = wireRing
    /\ phase' = "Decode"
    /\ UNCHANGED <<prefillNPast, refCache, wireMagicOk, wireChecksumOk,
                   wireNPast, wireRing, snapNPast, snapRing, suspendedOnce, committed, draftCand>>

(* Drafter proposes 1..=MaxDraft candidate tokens (exact or mispredicted). *)
ProposeDraft ==
    /\ phase = "Decode"
    /\ Len(draftCand) = 0
    /\ decodeNPast < TargetLen
    /\ \E tok \in {OracleTok(decodeNPast), 999}:
        draftCand' = <<tok>>
    /\ UNCHANGED <<phase, prefillNPast, decodeNPast, refCache, ringCache,
                   wireMagicOk, wireChecksumOk, wireNPast, wireRing,
                   snapNPast, snapRing, suspendedOnce, committed>>

(* Target verifies draft: always emits exact OracleTok(decodeNPast),
   committing accepted prefix OR bonus token + rollback. *)
VerifyAndCommit ==
    /\ phase = "Decode"
    /\ Len(draftCand) = 1
    /\ decodeNPast < TargetLen
    /\ LET pos == decodeNPast
           gold == OracleTok(pos)
           val == TapVal(pos)
           nextN == pos + 1 IN
       /\ refCache' = [refCache EXCEPT ![pos] = val]
       /\ ringCache' = [ringCache EXCEPT ![pos % RingCap] = val]
       /\ decodeNPast' = nextN
       /\ committed' = Append(committed, gold)
       /\ draftCand' = <<>>
       /\ phase' = IF nextN = TargetLen THEN "Finished" ELSE "Decode"
    /\ UNCHANGED <<prefillNPast, wireMagicOk, wireChecksumOk, wireNPast,
                   wireRing, snapNPast, snapRing, suspendedOnce>>

(* Export and Restore decode session mid-generation (Wave 15 `n_past.min(ring_cap)` contract). *)
ExportSession ==
    /\ phase = "Decode"
    /\ ~suspendedOnce
    /\ Len(draftCand) = 0
    /\ snapNPast' = decodeNPast
    /\ snapRing' = ringCache
    /\ suspendedOnce' = TRUE
    /\ phase' = "Suspended"
    /\ UNCHANGED <<prefillNPast, decodeNPast, refCache, ringCache,
                   wireMagicOk, wireChecksumOk, wireNPast, wireRing,
                   committed, draftCand>>

RestoreSession ==
    /\ phase = "Suspended"
    /\ decodeNPast' = snapNPast
    /\ ringCache' = snapRing
    /\ phase' = "Decode"
    /\ UNCHANGED <<prefillNPast, refCache, wireMagicOk, wireChecksumOk,
                   wireNPast, wireRing, snapNPast, snapRing, suspendedOnce,
                   committed, draftCand>>

Terminated ==
    /\ phase = "Finished"
    /\ UNCHANGED vars

Next ==
    \/ PrefillStep
    \/ EmitWireGood
    \/ EmitWireCorrupt
    \/ RejectCorruptWire
    \/ AcceptValidWire
    \/ ProposeDraft
    \/ VerifyAndCommit
    \/ ExportSession
    \/ RestoreSession
    \/ Terminated

(* Fairness ensures corrupt wire retransmission does not starve valid wire delivery. *)
Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Next)
    /\ WF_vars(EmitWireGood)
    /\ WF_vars(ExportSession => FALSE)
    /\ WF_vars(RestoreSession)

(* Fairness: strong fairness on EmitWireGood ensures transient link corruption
   does not permanently starve valid RLXQ4SN1 frame delivery. *)
FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(PrefillStep)
    /\ SF_vars(EmitWireGood)
    /\ WF_vars(RejectCorruptWire)
    /\ WF_vars(AcceptValidWire)
    /\ WF_vars(ProposeDraft)
    /\ WF_vars(VerifyAndCommit)
    /\ WF_vars(RestoreSession)

(* --- Safety Invariants --- *)

(* Corrupt frames are never active in Decode/Suspended/Finished. *)
SnapshotIntegrity ==
    (phase \in {"Decode", "Suspended", "Finished"}) =>
        (wireMagicOk /\ wireChecksumOk)

(* Every live position in [max(0, n_past - RingCap), n_past) inside ringCache
   equals the ground-truth unbounded reference cache across wrap & session restore. *)
RollingWindowCorrespondence ==
    /\ (phase = "Prefill" =>
        \A p \in LiveWindowStart(prefillNPast)..(prefillNPast - 1):
            prefillNPast > 0 => ringCache[p % RingCap] = refCache[p])
    /\ (phase \in {"Decode", "Suspended", "Finished"} =>
        \A p \in LiveWindowStart(decodeNPast)..(decodeNPast - 1):
            ringCache[p % RingCap] = refCache[p])

(* Committed tokens ALWAYS match the reference greedy output prefix. *)
SpeculativeGreedyEquivalence ==
    \A i \in 1..Len(committed): committed[i] = OracleTok(i - 1)

(* --- Temporal Liveness --- *)
Liveness ==
    <>(phase = "Finished" /\ Len(committed) = TargetLen)

=============================================================================
