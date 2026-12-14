---- MODULE f03_mod_func_recursive ----
EXTENDS Naturals

VARIABLE v

fact[n \in 0..4] == IF n = 0 THEN 1 ELSE n * fact[n - 1]

Init == v = 0

Next == v' = (v + 1) % 5

Inv == fact[v] >= 1 /\ fact[4] = 24
====
