---- MODULE f02_structured_proof ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM T == TRUE
PROOF
<1>1. TRUE
  OBVIOUS
<1> QED
  BY <1>1
====
