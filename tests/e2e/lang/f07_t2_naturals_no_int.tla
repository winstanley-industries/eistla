---- MODULE f07_t2_naturals_no_int ----
EXTENDS Naturals

VARIABLE x

Init == x = 1

Next == x' = x

Inv == x \in Int
====
