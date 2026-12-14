---- MODULE F6_UnionLetSwapErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET S == {"a"} IN 5 \in (Nat \cup S)
====
