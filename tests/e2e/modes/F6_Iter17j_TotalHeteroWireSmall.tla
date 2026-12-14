---- MODULE F6_Iter17j_TotalHeteroWireSmall ----
EXTENDS Integers
VARIABLES x, A
Init == x = 0 /\ A = {k \in 1..5 : k = "a"}
Next == x' = (IF 1 \in A THEN 1 ELSE 0) /\ A' = A
====
