---- MODULE F6_Iter8_UnchTypeErr ----
VARIABLE x
Init == x = 1
Next == (x' = "a" /\ UNCHANGED x) \/ (x' = 1)
====
