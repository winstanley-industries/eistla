---- MODULE F6_Iter9_SCOrTwoVarsBound ----
VARIABLE x, y
Init == x = 1 /\ y = 1
Next == x' = 1 /\ (TRUE \/ x = "a") /\ y' = 1
====
