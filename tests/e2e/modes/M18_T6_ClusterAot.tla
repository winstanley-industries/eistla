---- MODULE M18_T6_ClusterAot ----
EXTENDS Naturals

VARIABLE a, b

Init == a = 0 /\ b = 0

Next ==
    \/ (a' = (a + 1) % 4 /\ b' = b)
    \/ (a' = a /\ b' = (b + 1) % 3)

Inv == a \in 0..3 /\ b \in 0..2
====
