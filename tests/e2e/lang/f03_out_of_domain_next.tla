---- MODULE f03_out_of_domain_next ----
EXTENDS Naturals

VARIABLE v

f[x \in 1..3] == x + 1

Init == v = 1

Next == v' = f[99]
====
