; Z3 SMT-LIB2 64-bit Bitvector Universal Proofs for `ByteRange`
; Models `crates/core/rlx-ir/src/arena_range.rs`.
; Every `(check-sat)` checks negation of a theorem and MUST return `unsat`.
; Zero `assert` bounds on input domain except where explicit precondition stated.

(set-logic QF_BV)

(define-fun u64_max () (_ BitVec 64) #xffffffffffffffff)

; Standard SMT-LIB2 unsigned 64-bit no-overflow predicate
(define-fun no_add_ovf ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (bvuge (bvadd a b) a))

; Saturating addition matching `usize::saturating_add` in `ByteRange::end()`
(define-fun sat_add ((off (_ BitVec 64)) (len (_ BitVec 64))) (_ BitVec 64)
  (ite (no_add_ovf off len)
       (bvadd off len)
       u64_max))

; Half-open interval overlap matching `ByteRange::overlaps()`
(define-fun br_overlaps
  ((off1 (_ BitVec 64)) (len1 (_ BitVec 64))
   (off2 (_ BitVec 64)) (len2 (_ BitVec 64))) Bool
  (and (not (= len1 #x0000000000000000))
       (not (= len2 #x0000000000000000))
       (bvult off1 (sat_add off2 len2))
       (bvult off2 (sat_add off1 len1))))

(declare-const off1 (_ BitVec 64))
(declare-const len1 (_ BitVec 64))
(declare-const off2 (_ BitVec 64))
(declare-const len2 (_ BitVec 64))
(declare-const x (_ BitVec 64))

; Theorem 1: Commutativity over ALL 2^256 combinations of (off1, len1, off2, len2)
(push)
(assert (not (= (br_overlaps off1 len1 off2 len2)
                (br_overlaps off2 len2 off1 len1))))
(echo "T1_commutativity:")
(check-sat)
(pop)

; Theorem 2: Zero-length emptiness (for any zero len1 or len2, never overlaps)
(push)
(assert (or (= len1 #x0000000000000000) (= len2 #x0000000000000000)))
(assert (br_overlaps off1 len1 off2 len2))
(echo "T2_zero_length_empty:")
(check-sat)
(pop)

; Theorem 3: Common-byte soundness - if both non-overflowing and x is in both [off, off+len),
; then br_overlaps MUST hold.
(push)
(assert (no_add_ovf off1 len1))
(assert (no_add_ovf off2 len2))
(assert (bvule off1 x))
(assert (bvult x (bvadd off1 len1)))
(assert (bvule off2 x))
(assert (bvult x (bvadd off2 len2)))
(assert (not (br_overlaps off1 len1 off2 len2)))
(echo "T3_witness_implies_overlaps:")
(check-sat)
(pop)

; Theorem 4: Common-byte completeness - if br_overlaps holds (even with saturation),
; the witness byte max(off1, off2) lies inside both half-open saturated ranges!
(push)
(assert (br_overlaps off1 len1 off2 len2))
(define-fun w () (_ BitVec 64) (ite (bvuge off1 off2) off1 off2))
(assert (not (and (bvule off1 w) (bvult w (sat_add off1 len1))
                  (bvule off2 w) (bvult w (sat_add off2 len2)))))
(echo "T4_overlaps_implies_max_off_witness:")
(check-sat)
(pop)

; Theorem 5: Saturation safety - a wrapped naive (off1 + len1) could wrap past 0
; and violate containment, whereas `sat_add` ensures off1 <= sat_add(off1, len1).
(push)
(assert (bvugt off1 (sat_add off1 len1)))
(echo "T5_sat_add_monotonic:")
(check-sat)
(pop)
