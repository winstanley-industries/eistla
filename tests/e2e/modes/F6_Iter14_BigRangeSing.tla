---- MODULE F6_Iter14_BigRangeSing ----
EXTENDS Naturals, FiniteSets

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET D == 1..5000000
      F == [s \in D |-> 1]
      G == [f \in [D -> {1}] |-> 1]
  IN /\ F \in [D -> {1}]
     /\ G[F] = 1
     /\ G = G
     /\ [D -> {}] = {}
     /\ [D -> {1}] = {F}
     /\ Cardinality([D -> {1}]) = 1
====
