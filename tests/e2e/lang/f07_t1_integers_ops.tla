---- MODULE f07_t1_integers_ops ----
EXTENDS Integers

VARIABLE x

Init == x = -1

Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = -1)

Inv == (x \in Int) /\ (x \in -1..1)
====
