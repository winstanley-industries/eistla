---- MODULE f03_out_of_domain_inv2 ----
EXTENDS Naturals

VARIABLE v

f[x \in {0}] == x + 1

Init == v = 0

Next == v' = 1

Inv == f[v] >= 1
====
