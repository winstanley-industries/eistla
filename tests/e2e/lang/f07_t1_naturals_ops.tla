---- MODULE f07_t1_naturals_ops ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == (x < 2 /\ x' = (x + 1) * 1) \/ (x = 2 /\ x' = 0)

Inv == (x \in 0..2) /\ (x \in Nat) /\ ((x \div 1) >= 0) /\ ((x % 3) = x)
====
