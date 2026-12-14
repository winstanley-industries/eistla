---- MODULE f02_named_sequent ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM InitInv ==
  ASSUME Init
  PROVE Inv
PROOF OMITTED

LEMMA Lem ==
  ASSUME NEW n \in Nat
  PROVE n + 0 = n
OMITTED

PROPOSITION Prop ==
  ASSUME NEW n \in Nat
  PROVE n = n
OBVIOUS
====
