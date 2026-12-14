---- MODULE F6_Iter7_ActFuncAppErr ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == LET S == {"a"} IN [k \in (Nat \cup S) |-> x' = k][5]
Inv == x >= 0
====
