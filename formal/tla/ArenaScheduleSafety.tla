------------------------- MODULE ArenaScheduleSafety -------------------------
(*
 * Formal TLA+ specification of RLX's arena memory-plan execution and
 * Metal ICB fence barrier ordering (`crates/core/rlx-compile/src/plan_check.rs`
 * and `crates/backends/rlx-metal/src/icb.rs`).
 *
 * Models:
 *   - Nodes 0..NumNodes-1 forming an execution DAG:
 *       0: root input node     (slot [0, 2))
 *       1: depends on {0}      (slot [2, 4))
 *       2: depends on {0}      (slot [4, 6))
 *       3: depends on {1, 2}   (reuses slot [0, 2) once 1 & 2 finished reading 0)
 *       4: graph output        (slot [6, 8), depends on {3})
 *   - Epoch-based Metal memory barriers (fences): concurrent ICB commands within
 *     an epoch must have pairwise-disjoint read/write byte ranges unless separated
 *     by a fence boundary.
 *
 * Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna (RLX)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS ArenaSize

ASSUME ArenaSize \in Nat /\ ArenaSize = 8

Nodes == 0..4
Outputs == {4}

Deps(n) ==
    CASE n = 0 -> {}
      [] n = 1 -> {0}
      [] n = 2 -> {0}
      [] n = 3 -> {1, 2}
      [] n = 4 -> {3}

(* Byte interval [off, off + size) assigned to node n *)
SlotOff(n) ==
    CASE n = 0 -> 0
      [] n = 1 -> 2
      [] n = 2 -> 4
      [] n = 3 -> 0   \* Reuses slot 0 after 1 & 2 complete!
      [] n = 4 -> 6

SlotSize(n) == 2

RangesOverlap(aOff, aSz, bOff, bSz) ==
    /\ aSz > 0 /\ bSz > 0
    /\ aOff < bOff + bSz
    /\ bOff < aOff + aSz

NodesOverlap(a, b) ==
    RangesOverlap(SlotOff(a), SlotSize(a), SlotOff(b), SlotSize(b))

VARIABLES
    state,         \* state[n] \in {"Pending", "Running", "Done"}
    epoch,         \* current ICB fence epoch >= 0
    nodeEpoch,     \* epoch in which node n ran (0 if Pending)
    writtenBy,     \* writtenBy[byte] \in Nodes \cup {99} (99 = uninitialized)
    stepSeq        \* monotonic step counter

vars == <<state, epoch, nodeEpoch, writtenBy, stepSeq>>

TypeOK ==
    /\ state \in [Nodes -> {"Pending", "Running", "Done"}]
    /\ epoch \in Nat
    /\ nodeEpoch \in [Nodes -> Nat]
    /\ writtenBy \in [0..(ArenaSize - 1) -> (Nodes \cup {99})]
    /\ stepSeq \in Nat

Init ==
    /\ state = [n \in Nodes |-> "Pending"]
    /\ epoch = 1
    /\ nodeEpoch = [n \in Nodes |-> 0]
    /\ writtenBy = [b \in 0..(ArenaSize - 1) |-> 99]
    /\ stepSeq = 0

(* Ready inputs + no live storage/ICB hazard within the current concurrent epoch *)
CanStart(n) ==
    /\ state[n] = "Pending"
    /\ \A d \in Deps(n): state[d] = "Done"
    /\ SlotOff(n) + SlotSize(n) <= ArenaSize
    \* Liveness hazard check: cannot overwrite bytes of a node whose consumers are not all Done
    /\ \A m \in Nodes \ {n}:
        (state[m] = "Done" /\ NodesOverlap(n, m) /\
         (\E c \in Nodes: m \in Deps(c) /\ state[c] /= "Done")) => FALSE
    \* Output protection: cannot overwrite a completed output
    /\ \A o \in Outputs: (state[o] = "Done" /\ NodesOverlap(n, o)) => FALSE
    \* Concurrent ICB hazard check: no currently Running node conflicts with n
    /\ \A r \in Nodes:
        state[r] = "Running" =>
            /\ ~NodesOverlap(n, r)
            /\ \A d \in Deps(n): ~NodesOverlap(d, r)
            /\ \A d \in Deps(r): ~NodesOverlap(n, d)

StartNode(n) ==
    /\ CanStart(n)
    /\ state' = [state EXCEPT ![n] = "Running"]
    /\ nodeEpoch' = [nodeEpoch EXCEPT ![n] = epoch]
    /\ UNCHANGED <<epoch, writtenBy, stepSeq>>

FinishNode(n) ==
    /\ state[n] = "Running"
    /\ state' = [state EXCEPT ![n] = "Done"]
    /\ writtenBy' = [b \in 0..(ArenaSize - 1) |->
                        IF b >= SlotOff(n) /\ b < SlotOff(n) + SlotSize(n)
                        THEN n
                        ELSE writtenBy[b]]
    /\ stepSeq' = stepSeq + 1
    /\ UNCHANGED <<epoch, nodeEpoch>>

(* Insert a Metal memoryBarrier fence between ICB segments when idle/between waves *)
InsertFence ==
    /\ \E n \in Nodes: state[n] = "Pending"
    /\ \A r \in Nodes: state[r] /= "Running"
    /\ \E d \in Nodes: state[d] = "Done" /\ nodeEpoch[d] = epoch
    /\ epoch' = epoch + 1
    /\ UNCHANGED <<state, nodeEpoch, writtenBy, stepSeq>>

Terminated ==
    /\ \A n \in Nodes: state[n] = "Done"
    /\ UNCHANGED vars

Next ==
    \/ (\E n \in Nodes: StartNode(n) \/ FinishNode(n) \/ InsertFence)
    \/ Terminated

FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Next)

(* --- Safety Invariants --- *)

TopologicalSoundness ==
    \A n \in Nodes:
        state[n] \in {"Running", "Done"} => \A d \in Deps(n): state[d] = "Done"

NoOutOfArena ==
    \A n \in Nodes: state[n] \in {"Running", "Done"} => SlotOff(n) + SlotSize(n) <= ArenaSize

(* Every time node n is Running or Done and has pending downstream consumers (or is an Output),
   every byte in its slot is still owned by n. *)
NoReadAfterOverwrite ==
    \A n \in Nodes:
        (state[n] = "Done" /\ (n \in Outputs \/ \E c \in Nodes: n \in Deps(c) /\ state[c] = "Pending")) =>
            \A b \in SlotOff(n)..(SlotOff(n) + SlotSize(n) - 1): writtenBy[b] = n

(* No two concurrently Running ICB commands overlap each other's write or input bytes. *)
IcbFenceHazardFreedom ==
    \A a, b \in Nodes:
        (a /= b /\ state[a] = "Running" /\ state[b] = "Running") =>
            /\ ~NodesOverlap(a, b)
            /\ \A d \in Deps(a): ~NodesOverlap(d, b)

(* --- Temporal Liveness --- *)
EventualAllScheduled ==
    <>[](\A n \in Nodes: state[n] = "Done")

=============================================================================
