---- MODULE F6_Iter5NatCrossEmptyErr ----
EXTENDS Integers
ASSUME (Nat \X {}) \subseteq 1
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
