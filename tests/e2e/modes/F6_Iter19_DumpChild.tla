---- MODULE F6_Iter19_DumpChild ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' \in {1, 2}
Inv == x = 0
====
