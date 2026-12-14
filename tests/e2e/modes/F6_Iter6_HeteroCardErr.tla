---- MODULE F6_Iter6_HeteroCardErr ----
EXTENDS Integers, FiniteSets
VARIABLE x
ASSUME Cardinality({"a", 1}) = 2
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
