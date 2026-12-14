---- MODULE f07_t1_reals_exports_integers ----
EXTENDS Reals

VARIABLE x

Init == x = -1

Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = -1)

Inv == (x \in Int) /\ (0 \in Nat) /\ (x \in -1..1)
====
