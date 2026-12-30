; Z3 SMT-LIB2 Universal 64-bit Modulo Partition Proofs for Rolling-Window Ring Indexing
; Models `DflashDrafter::inject` two-slice wrap-around in `rlx-dflash/src/runner.rs`:
;   off = w_pos % ring_cap
;   first = min(w_n, ring_cap - off)
;   second = w_n - first
; Uses exact mathematical integer arithmetic constrained to [0, 2^64) (`usize` domain)
; so `div`/`mod` are proved universally for ALL 64-bit values without divisor bit-blasting.
; Every `(check-sat)` MUST return `unsat`.

(set-logic NIA)

(define-fun U64_MAX () Int 18446744073709551615)

(declare-const w_pos Int)
(declare-const ring_cap Int)
(declare-const w_n Int)
(declare-const i Int)

; Exact 64-bit usize domain bounds + runtime preconditions
(assert (and (<= 0 w_pos) (<= w_pos U64_MAX)))
(assert (and (< 0 ring_cap) (<= ring_cap U64_MAX)))
(assert (and (<= 0 w_n) (<= w_n ring_cap)))
(assert (<= (+ w_pos w_n) U64_MAX))
(assert (and (<= 0 i) (< i w_n)))

(define-fun off () Int (mod w_pos ring_cap))
(define-fun rem_to_end () Int (- ring_cap off))
(define-fun first () Int (ite (<= w_n rem_to_end) w_n rem_to_end))
(define-fun second () Int (- w_n first))

(define-fun target_slot () Int
  (ite (< i first) (+ off i) (- i first)))

; Theorem 1: Both slices stay strictly inside [0, ring_cap)
(push)
(assert (not (and (<= 0 target_slot) (< target_slot ring_cap))))
(echo "T1_target_slot_in_ring:")
(check-sat)
(pop)

; Theorem 2: Partition conservation and bounds (no usize underflow)
(push)
(assert (not (and (<= 0 off) (< off ring_cap)
                  (<= 0 first) (<= first w_n)
                  (= (+ first second) w_n))))
(echo "T2_split_exact_partition:")
(check-sat)
(pop)

; Theorem 3: For every index i in 0..w_n, target_slot == (w_pos + i) mod ring_cap
(push)
(assert (not (= target_slot (mod (+ w_pos i) ring_cap))))
(echo "T3_target_slot_matches_modulo:")
(check-sat)
(pop)
