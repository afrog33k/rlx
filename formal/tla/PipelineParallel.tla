------------------------- MODULE PipelineParallel -------------------------
(*
 * Formal TLA+ specification of RLX's pipeline-parallel forward orchestration
 * and teardown barrier contract (`crates/core/rlx-distributed/src/pipeline.rs`).
 *
 * Models:
 *   - Ranks 0 .. N-1, where rank N-1 = First, 1..N-2 = Middle, 0 = Last
 *   - Point-to-point hidden-state relay (TAG_PIPE_HIDDEN from rank r+1 to r)
 *   - Collective token broadcast from rank 0 (broadcast(0, tok))
 *   - Graceful timeout on hidden-state receive (`StepOptions.timeout`)
 *   - Teardown barrier (`PipelineCoordinator::barrier`) prior to drop
 *
 * Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna (RLX)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS N, MaxSteps

ASSUME /\ N \in Nat
       /\ N >= 2
       /\ MaxSteps \in Nat
       /\ MaxSteps >= 1

Ranks == 0 .. (N - 1)
Tokens == 1 .. MaxSteps
EMPTY == 0
PayloadOrEmpty == {EMPTY} \cup Tokens

RoleOf(r) ==
    IF r = N - 1 THEN "First"
    ELSE IF r = 0 THEN "Last"
    ELSE "Middle"

ASSUME /\ RoleOf(N - 1) = "First"
       /\ RoleOf(0) = "Last"
       /\ \A r \in Ranks \ {0, N - 1}: RoleOf(r) = "Middle"

VARIABLES
    pc,          \* pc[r]: control state of rank r
    step,        \* step[r]: completed steps 0..MaxSteps
    tokens,      \* tokens[r]: sequence of committed tokens on rank r
    hiddenCh,    \* hiddenCh[r]: "None" or token-derived hidden payload waiting for rank r
    bcastMsg,    \* bcastMsg: "None" or current step's broadcast token from rank 0
    bcastEpoch,  \* bcastEpoch: monotonically incremented when rank 0 publishes a token
    bcastSeen,   \* bcastSeen[r]: highest broadcast epoch consumed by rank r
    faulted      \* faulted: TRUE if any timeout / peer failure occurred

vars == <<pc, step, tokens, hiddenCh, bcastMsg, bcastEpoch, bcastSeen, faulted>>

TypeOK ==
    /\ pc \in [Ranks -> {"Idle", "SentHidden", "GotLogits", "Done", "Faulted", "Barrier", "TornDown"}]
    /\ step \in [Ranks -> 0..MaxSteps]
    /\ tokens \in [Ranks -> Seq(Tokens)]
    /\ \A r \in Ranks: hiddenCh[r] \in PayloadOrEmpty
    /\ bcastMsg \in PayloadOrEmpty
    /\ bcastEpoch \in 0..MaxSteps
    /\ bcastSeen \in [Ranks -> 0..MaxSteps]
    /\ faulted \in BOOLEAN

Init ==
    /\ pc = [r \in Ranks |-> "Idle"]
    /\ step = [r \in Ranks |-> 0]
    /\ tokens = [r \in Ranks |-> <<>>]
    /\ hiddenCh = [r \in Ranks |-> EMPTY]
    /\ bcastMsg = EMPTY
    /\ bcastEpoch = 0
    /\ bcastSeen = [r \in Ranks |-> 0]
    /\ faulted = FALSE

(* Rank N-1 (First) starts a step when Idle, computes hidden, and sends to N-2. *)
FirstSendHidden(r) ==
    /\ RoleOf(r) = "First"
    /\ pc[r] = "Idle"
    /\ step[r] < MaxSteps
    /\ ~faulted
    /\ bcastSeen[r] = step[r]
    /\ hiddenCh[r - 1] = EMPTY
    /\ hiddenCh' = [hiddenCh EXCEPT ![r - 1] = step[r] + 1]
    /\ pc' = [pc EXCEPT ![r] = "SentHidden"]
    /\ UNCHANGED <<step, tokens, bcastMsg, bcastEpoch, bcastSeen, faulted>>

(* Middle rank receives hidden from r+1, transforms it, and forwards to r-1. *)
MiddleRelay(r) ==
    /\ RoleOf(r) = "Middle"
    /\ pc[r] = "Idle"
    /\ step[r] < MaxSteps
    /\ ~faulted
    /\ hiddenCh[r] /= EMPTY
    /\ hiddenCh[r - 1] = EMPTY
    /\ LET h == hiddenCh[r] IN
       hiddenCh' = [hiddenCh EXCEPT ![r] = EMPTY, ![r - 1] = h]
    /\ pc' = [pc EXCEPT ![r] = "SentHidden"]
    /\ UNCHANGED <<step, tokens, bcastMsg, bcastEpoch, bcastSeen, faulted>>

(* Last rank (0) receives hidden from rank 1 and samples the next token. *)
LastSample(r) ==
    /\ RoleOf(r) = "Last"
    /\ pc[r] = "Idle"
    /\ step[r] < MaxSteps
    /\ ~faulted
    /\ hiddenCh[r] /= EMPTY
    /\ bcastEpoch = step[r]
    /\ LET tok == hiddenCh[r] IN
       /\ hiddenCh' = [hiddenCh EXCEPT ![r] = EMPTY]
       /\ bcastMsg' = tok
       /\ bcastEpoch' = bcastEpoch + 1
       /\ pc' = [pc EXCEPT ![r] = "GotLogits"]
    /\ UNCHANGED <<step, tokens, bcastSeen, faulted>>

(* Broadcast completion: once rank 0 published epoch = step[r] + 1, each rank appends tok. *)
ConsumeBroadcast(r) ==
    /\ pc[r] \in {"SentHidden", "GotLogits"}
    /\ bcastMsg /= EMPTY
    /\ bcastEpoch = step[r] + 1
    /\ bcastSeen[r] = step[r]
    /\ tokens' = [tokens EXCEPT ![r] = Append(@, bcastMsg)]
    /\ step' = [step EXCEPT ![r] = step[r] + 1]
    /\ bcastSeen' = [bcastSeen EXCEPT ![r] = bcastEpoch]
    /\ pc' = [pc EXCEPT ![r] = IF step[r] + 1 = MaxSteps THEN "Done" ELSE "Idle"]
    /\ UNCHANGED <<hiddenCh, bcastMsg, bcastEpoch, faulted>>

(* Bounded timeout fault on recv_hidden when peer stops responding. *)
RecvTimeout(r) ==
    /\ RoleOf(r) \in {"Middle", "Last"}
    /\ pc[r] = "Idle"
    /\ step[r] < MaxSteps
    /\ hiddenCh[r] = EMPTY
    /\ ~faulted
    /\ faulted' = TRUE
    /\ pc' = [pc EXCEPT ![r] = "Faulted"]
    /\ UNCHANGED <<step, tokens, hiddenCh, bcastMsg, bcastEpoch, bcastSeen>>

(* Rank enters shutdown barrier once finished or fault-propagated (even if waiting mid-step). *)
EnterBarrier(r) ==
    /\ pc[r] \in {"Done", "Faulted", "Idle", "SentHidden", "GotLogits"}
    /\ (pc[r] \in {"Done", "Faulted"} \/ faulted)
    /\ pc' = [pc EXCEPT ![r] = "Barrier"]
    /\ UNCHANGED <<step, tokens, hiddenCh, bcastMsg, bcastEpoch, bcastSeen, faulted>>

(* Teardown contract: NO rank may drop ProcessGroup until ALL ranks reached Barrier/TornDown. *)
TearDown(r) ==
    /\ pc[r] = "Barrier"
    /\ \A q \in Ranks: pc[q] \in {"Barrier", "TornDown"}
    /\ pc' = [pc EXCEPT ![r] = "TornDown"]
    /\ UNCHANGED <<step, tokens, hiddenCh, bcastMsg, bcastEpoch, bcastSeen, faulted>>

Terminated ==
    /\ \A r \in Ranks: pc[r] = "TornDown"
    /\ UNCHANGED vars

Next ==
    \/ (\E r \in Ranks:
            FirstSendHidden(r)
         \/ MiddleRelay(r)
         \/ LastSample(r)
         \/ ConsumeBroadcast(r)
         \/ RecvTimeout(r)
         \/ EnterBarrier(r)
         \/ TearDown(r))
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* --- Safety Invariants --- *)

RoleAgreement ==
    \A r \in Ranks:
        /\ (pc[r] \in {"Idle", "SentHidden", "GotLogits", "Done", "Faulted", "Barrier", "TornDown"})
        /\ ((r = N - 1) => RoleOf(r) = "First")
        /\ ((r = 0) => RoleOf(r) = "Last")
        /\ ((r > 0 /\ r < N - 1) => RoleOf(r) = "Middle")

(* At every step boundary, all ranks agree identically on committed token history. *)
TokenLockstepAgreement ==
    \A r, q \in Ranks:
        (step[r] = step[q] /\ pc[r] \in {"Idle", "Done", "TornDown"} /\ pc[q] \in {"Idle", "Done", "TornDown"})
        => tokens[r] = tokens[q]

(* No rank tears down its transport while any peer has not entered Barrier/TornDown,
   nor while any rank in healthy completion is still waiting for hidden/broadcast messages. *)
NoUseAfterTeardown ==
    (\E r \in Ranks: pc[r] = "TornDown") =>
        /\ \A q \in Ranks: pc[q] \in {"Barrier", "TornDown"}
        /\ (~faulted => \A q \in Ranks: step[q] = MaxSteps /\ hiddenCh[q] = EMPTY)

(* In the absence of a timeout fault, once all ranks reach Barrier they share the full token trace. *)
HealthyTerminationAgreement ==
    (\A r \in Ranks: pc[r] = "TornDown" /\ ~faulted) =>
        \A r, q \in Ranks: Len(tokens[r]) = MaxSteps /\ tokens[r] = tokens[q]

(* --- Temporal Liveness --- *)

EventualCompletion ==
    <>[](\A r \in Ranks: pc[r] = "TornDown")

=============================================================================
