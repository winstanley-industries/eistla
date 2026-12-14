---- MODULE F6_Iter13_BigFiltDomFuncState ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET F == [s \in SUBSET (1..25) |-> x]
      G == [s \in {y \in DOMAIN F : 1 \in y} |-> x + 1]
  IN G[{1}] = x + 1 /\ ~({} \in DOMAIN G)
====
