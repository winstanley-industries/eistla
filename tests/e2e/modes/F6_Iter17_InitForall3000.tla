---- MODULE F6_Iter17_InitForall3000 ----
EXTENDS Naturals
VARIABLE x

Init == \A k \in 1..3000 : k > 0 /\ x = 0

Next == x = 0 /\ x' = 1
====
