---- MODULE F6_Iter13_BigWithoutDomFuncState ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET F == [s \in SUBSET (1..25) |-> x]
      G == [s \in (DOMAIN F) \ {{1}} |-> F[s]]
  IN G[{}] = x /\ ~({1} \in DOMAIN G)
====
