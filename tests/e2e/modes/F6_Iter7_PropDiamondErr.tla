---- MODULE F6_Iter7_PropDiamondErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
f == [i \in {1} |-> 1]
Prop == <>(f[99] = 1)
====
