---- MODULE F6_Iter17j_TotalHeteroWireBig ----
EXTENDS Integers
VARIABLES x, A
Init == x = 0 /\ A = {k \in 1..5000000 : k = "a"}
Next == x' = (IF 1 \in A THEN 1 ELSE 0) /\ A' = A
====
