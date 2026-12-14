---- MODULE F6_Iter6_UnionStrThenSeqErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME Cardinality({"ab"} \cup {<<"a", "b">>}) = 1
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
