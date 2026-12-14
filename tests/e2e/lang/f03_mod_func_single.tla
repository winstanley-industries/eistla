---- MODULE f03_mod_func_single ----
EXTENDS Naturals

VARIABLE v

dbl[x \in 0..3] == x * 2

Init == v = 0

Next == v' = (v + 1) % 4

Inv == dbl[v] = v * 2
====
