---- MODULE F6_Iter8b_NegUnch ----
VARIABLE x
Init == x = 1
Next == x' = "a" /\ ~(UNCHANGED x)
====
