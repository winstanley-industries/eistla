---- MODULE f06_t1_cdot_syntax ----
EXTENDS Naturals

VARIABLE x

A == x < 2 /\ x' = x + 1
B == x' = x * 2
Composed == A \cdot B

Init == x = 0

Next == x' = (x + 1) % 2

Inv == x \in {0, 1}
====
