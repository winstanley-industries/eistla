---- MODULE F6_Iter14_SetPredSub26 ----
EXTENDS Naturals, FiniteSets

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  /\ {s \in SUBSET (1..26) : s = {}} = {{}}
  /\ Cardinality({s \in SUBSET (1..26) : s = {}}) = 1
  /\ {s \in SUBSET (1..26) : FALSE} = {}
====
