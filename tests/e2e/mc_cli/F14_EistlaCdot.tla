---- MODULE F14_EistlaCdot ----
EXTENDS Integers
VARIABLE x

Init == x = 0
IncOne == x' = x + 1
Double == x' = x * 2
Next == (x < 4 /\ (IncOne \cdot Double)) \/ (x >= 4 /\ x' = x)
Safe == x <= 6
====
