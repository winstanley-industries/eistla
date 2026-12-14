---- MODULE F6_Iter19_MFailChkpt ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Inv == x = 0
====
