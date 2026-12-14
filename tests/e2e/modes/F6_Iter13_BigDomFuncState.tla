---- MODULE F6_Iter13_BigDomFuncState ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET F == [s \in SUBSET (1..25) |-> x]
      G == [s \in DOMAIN F |-> x + 1]
  IN G[{}] = x + 1 /\ G[{1}] = x + 1
====
