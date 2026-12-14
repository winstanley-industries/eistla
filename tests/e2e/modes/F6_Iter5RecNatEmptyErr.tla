---- MODULE F6_Iter5RecNatEmptyErr ----
EXTENDS Integers
ASSUME [b : Nat, a : {}] \subseteq 1
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
