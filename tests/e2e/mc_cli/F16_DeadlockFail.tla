---- MODULE F16_DeadlockFail ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x < 1 /\ x' = x + 1
====
