---- MODULE f03_empty_domain ----
EXTENDS Naturals

VARIABLE v

emptyF[x \in {}] == x + 1

Init == v = 0

Next == v' = 1 - v

Inv ==
  /\ DOMAIN emptyF = {}
  /\ DOMAIN (LET le[x \in {}] == x IN le) = {}
====
