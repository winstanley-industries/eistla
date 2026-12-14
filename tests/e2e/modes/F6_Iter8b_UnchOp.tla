---- MODULE F6_Iter8b_UnchOp ----
VARIABLE x
Init == x = 1
Op == IF x = 1 THEN 1 ELSE "a"
Next == x' = 2 /\ UNCHANGED Op
====
