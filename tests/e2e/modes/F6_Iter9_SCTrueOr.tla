---- MODULE F6_Iter9_SCTrueOr ----
VARIABLE x
Init == x = 1
Next == x' = 1 /\ (TRUE \/ x = "a")
====
