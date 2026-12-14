---- MODULE f06_t2_cdot_in_invariant ----
EXTENDS Naturals

VARIABLE x

A == x' = x + 1
B == x' = x + 1

Init == x = 0

Next == x' = x

Inv == (A \cdot B)
====
