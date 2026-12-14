---- MODULE f02_lemma_corollary_prop ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = (x + 1) % 3

Inv == x \in 0..2

LEMMA Init => x \in Nat
OMITTED

COROLLARY Inv => x >= 0
PROOF OMITTED

PROPOSITION x = 0 => x < 3
OMITTED
====
