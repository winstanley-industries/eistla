---- MODULE F15_MultiVarViol ----
EXTENDS Integers
VARIABLES x, y

Init == x = 0 /\ y = 0
Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (x = 3 /\ x' = 3 /\ y' = y)
Safe == x < 3
====
