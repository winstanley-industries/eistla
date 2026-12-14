---- MODULE F6_UnionSub1NatErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == 5 \in (SUBSET {1} \cup Nat)
====
