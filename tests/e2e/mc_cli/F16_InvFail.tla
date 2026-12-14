---- MODULE F16_InvFail ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x' = (x + 1) % 3
Safe == x < 2
====
