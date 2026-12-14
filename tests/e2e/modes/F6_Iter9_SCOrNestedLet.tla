---- MODULE F6_Iter9_SCOrNestedLet ----
VARIABLE x
Init == x = 1
Next == x' = 1 /\ (LET P == TRUE IN P \/ x = "a")
====
