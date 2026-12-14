---- MODULE F6_SubNatUnionMv ----
EXTENDS Integers
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == mv \in (SUBSET Nat \cup {mv})
====
