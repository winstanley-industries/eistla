---- MODULE M18_T1_ClusterBfs ----
EXTENDS Naturals

VARIABLE a, b

Init == a = 0 /\ b = 0

Next ==
    \/ (a' = (a + 1) % 6 /\ b' = b)
    \/ (a' = a /\ b' = (b + 1) % 4)

Inv == a \in 0..5 /\ b \in 0..3
====
