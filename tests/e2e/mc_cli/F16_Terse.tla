---- MODULE F16_Terse ----
EXTENDS Integers, TLC
VARIABLE x

Init == PrintT(SUBSET {1, 2}) /\ x = 0
Next == x' = x
====
