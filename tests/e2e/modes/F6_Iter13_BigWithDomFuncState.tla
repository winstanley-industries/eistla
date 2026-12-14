---- MODULE F6_Iter13_BigWithDomFuncState ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET F == [s \in SUBSET (1..25) |-> x]
      G == [s \in (DOMAIN F) \cup {{99}} |-> IF s \in DOMAIN F THEN F[s] ELSE 77 + x]
      d == DOMAIN G
  IN G[{1}] = x /\ G[{99}] = 77 + x /\ ({99} \in d)
====
