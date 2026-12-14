---- MODULE f03_out_of_domain_init ----
EXTENDS Naturals

VARIABLE v

f[x \in 1..3] == x + 1

Init == v = f[99]

Next == v' = v
====
