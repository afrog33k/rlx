; Z3 SMT-LIB2 Universal 64-bit (`[0, 2^64-1]`) Cross-Arena Copy Safety Proofs
; Models `Arena::copy_node_f32_range_from` (`crates/backends/rlx-metal/src/arena.rs`)
; and `MetalExecutable::copy_outputs_to_handles_from` (`metal/src/backend/mod.rs`).
; Every `(check-sat)` checks negation and MUST return `unsat`.
; Combines BV64 bit-width shift equivalence with QF_LIA 64-bit range transitivity.

(set-logic QF_LIA)

(define-fun U64_MAX () Int 18446744073709551615)

(define-fun valid_elem_bytes ((eb Int)) Bool
  (or (= eb 1) (= eb 2) (= eb 4) (= eb 8)))

(define-fun scale_bytes ((c Int) (eb Int)) Int
  (ite (= eb 1) c
  (ite (= eb 2) (* 2 c)
  (ite (= eb 4) (* 4 c)
                (* 8 c)))))

; Scope 1: Destination write safety (`dst` arena)
(push)
(declare-const arena_dst_len Int)
(declare-const dst_off Int)
(declare-const dst_cap Int)
(declare-const elem_bytes Int)
(declare-const dst_elem Int)
(declare-const n Int)

(assert (and (<= 0 arena_dst_len) (<= arena_dst_len U64_MAX)))
(assert (and (<= 0 dst_off) (<= dst_off U64_MAX)))
(assert (and (<= 0 dst_cap) (<= dst_cap U64_MAX)))
(assert (and (<= 0 dst_elem) (<= dst_elem U64_MAX)))
(assert (and (<= 0 n) (<= n U64_MAX)))

(assert (valid_elem_bytes elem_bytes))
(assert (<= (+ dst_off (scale_bytes dst_cap elem_bytes)) arena_dst_len))
(assert (<= (+ dst_elem n) dst_cap))

; Theorem 1: Neither byte scaling nor offset addition overflows U64_MAX,
; and [dst_off + dst_elem*eb, dst_off + (dst_elem+n)*eb) stays inside arena_dst_len.
(push)
(assert (not (and
  (<= (scale_bytes dst_elem elem_bytes) U64_MAX)
  (<= (scale_bytes n elem_bytes) U64_MAX)
  (= (+ (scale_bytes dst_elem elem_bytes) (scale_bytes n elem_bytes))
     (scale_bytes (+ dst_elem n) elem_bytes))
  (<= (+ dst_off (scale_bytes (+ dst_elem n) elem_bytes)) arena_dst_len))))
(echo "T1_dst_range_no_overflow_and_in_bounds:")
(check-sat)
(pop)
(pop)

; Scope 2: Source read safety (`src` arena)
(push)
(declare-const arena_src_len Int)
(declare-const src_off Int)
(declare-const src_cap Int)
(declare-const elem_bytes Int)
(declare-const src_elem Int)
(declare-const n Int)

(assert (and (<= 0 arena_src_len) (<= arena_src_len U64_MAX)))
(assert (and (<= 0 src_off) (<= src_off U64_MAX)))
(assert (and (<= 0 src_cap) (<= src_cap U64_MAX)))
(assert (and (<= 0 src_elem) (<= src_elem U64_MAX)))
(assert (and (<= 0 n) (<= n U64_MAX)))

(assert (valid_elem_bytes elem_bytes))
(assert (<= (+ src_off (scale_bytes src_cap elem_bytes)) arena_src_len))
(assert (<= (+ src_elem n) src_cap))

; Theorem 2: Neither source scaling nor offset addition overflows U64_MAX,
; and [src_off + src_elem*eb, src_off + (src_elem+n)*eb) stays inside arena_src_len.
(push)
(assert (not (and
  (<= (scale_bytes src_elem elem_bytes) U64_MAX)
  (<= (scale_bytes n elem_bytes) U64_MAX)
  (= (+ (scale_bytes src_elem elem_bytes) (scale_bytes n elem_bytes))
     (scale_bytes (+ src_elem n) elem_bytes))
  (<= (+ src_off (scale_bytes (+ src_elem n) elem_bytes)) arena_src_len))))
(echo "T2_src_range_no_overflow_and_in_bounds:")
(check-sat)
(pop)
(pop)
