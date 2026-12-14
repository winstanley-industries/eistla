---- MODULE f03_func_except_domain ----
EXTENDS Naturals

VARIABLE v

f[x \in 0..3] == x + 1

Init == v = 0

Next == v' = (v + 1) % 4

Inv ==
  LET g[x \in 0..3] == x * 2
  IN /\ DOMAIN f = 0..3
     /\ [f EXCEPT ![v] = 99][v] = 99
     /\ g[v] \in 0..6
====
