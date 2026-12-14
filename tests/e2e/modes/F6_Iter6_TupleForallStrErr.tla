---- MODULE F6_Iter6_TupleForallStrErr ----
EXTENDS Sequences
VARIABLE x
ASSUME \A <<a, b>> \in {"ab"} : a = "a"
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
