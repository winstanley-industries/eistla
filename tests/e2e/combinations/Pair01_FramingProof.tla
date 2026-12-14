\documentclass{article}
Prose preamble before the TLA+ module header for Pair01.
This exercises LaTeX/prose framing (F1) combined with TLAPS proof blocks (F2).

---- MODULE Pair01_FramingProof ----
EXTENDS Naturals

CONSTANT Limit
VARIABLE count

-----------------------------------------------------------------------------
(* Nested submodule inside the same file to test multi-module framing *)
---- MODULE Pair01_Inner ----
EXTENDS Naturals
Double(v) == v + v
====

INSTANCE Pair01_Inner

-----------------------------------------------------------------------------
Init == count = 0

Next ==
    \/ (count < Limit /\ count' = count + 1)
    \/ (count = Limit /\ count' = 0)

TypeOK == count \in 0..Limit /\ Double(count) <= 2 * Limit

Spec == Init /\ [][Next]_count

LEMMA InitType == Init => TypeOK
<1>a. ASSUME Init
      PROVE  TypeOK
  BY <1>a DEF Init, TypeOK, Double
<1>b. QED
  BY <1>a

PROPOSITION StepBound ==
    ASSUME NEW c \in 0..Limit
    PROVE  Double(c) >= c
PROOF OMITTED

COROLLARY NonNeg ==
    ASSUME count \in 0..Limit
    PROVE  count >= 0
PROOF OBVIOUS

THEOREM SpecInvariant == Spec => []TypeOK
<1>1. Init => TypeOK
  BY InitType
<1>2. TypeOK /\ [Next]_count => TypeOK'
  <2>1. USE DEF TypeOK, Next, Double
  <2>2. HIDE InitType
  <2>3. QED
    OBVIOUS
<1>3. QED
  BY <1>1, <1>2 DEF Spec

=============================================================================
Trailing commentary after the module footer should be ignored cleanly.
