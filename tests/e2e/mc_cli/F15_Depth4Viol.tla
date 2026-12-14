---- MODULE F15_Depth4Viol ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == (x < 4 /\ x' = x + 1) \/ (x = 4 /\ x' = 4)
Safe == x < 4
====
