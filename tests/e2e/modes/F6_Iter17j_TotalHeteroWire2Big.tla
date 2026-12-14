---- MODULE F6_Iter17j_TotalHeteroWire2Big ----
EXTENDS Integers
VARIABLES x, A
Init == x = 0 /\ A = {k \in 1..5000000 : (k = 1) \/ (k = "a")}
Next == x' = (IF 2 \in A THEN 1 ELSE 0) /\ A' = A
====
