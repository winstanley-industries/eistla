---- MODULE F6_Iter9_SCOrInInit ----
VARIABLE x
Init == x = 1 /\ (TRUE \/ x = "a")
Next == x' = 1
====
