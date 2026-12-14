---- MODULE F16_Success ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
Safe == x <= 2
====
