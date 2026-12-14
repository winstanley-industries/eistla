---- MODULE f02_bare_statements ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM T1 == 1 + 1 = 2

LEMMA L1 == 2 + 2 = 4

COROLLARY C1 == TRUE

PROPOSITION P1 == 0 \in Nat
====
