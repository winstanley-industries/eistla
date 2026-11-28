---- MODULE R18SubsetInfEq ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Inv == (SUBSET Nat = SUBSET Nat) /\ ~(SUBSET Nat = SUBSET Int)
====
