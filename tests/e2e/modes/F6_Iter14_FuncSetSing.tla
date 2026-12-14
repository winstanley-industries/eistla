---- MODULE F6_Iter14_FuncSetSing ----
EXTENDS Naturals, FiniteSets

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET D == SUBSET (1..25)
      F == [s \in D |-> x]
      F1 == [s \in D |-> 1]
      S == [D -> {1}]
      E == [D -> {}]
      G == [f \in S |-> 1]
  IN /\ F \in [DOMAIN F -> {x}]
     /\ ~(F \in [DOMAIN F -> {x + 1}])
     /\ IF x = 0 THEN
          /\ G[F1] = 1
          /\ G = G
          /\ ~(F \in E)
          /\ E = {}
          /\ [f \in E |-> 1] = <<>>
        ELSE
          /\ Cardinality(S) = 1
          /\ Cardinality(E) = 0
          /\ IsFiniteSet(S)
          /\ IsFiniteSet(E)
          /\ S = {F1}
          /\ {f \in S : f[{}] = 1} = {F1}
          /\ S \subseteq {F1}
          /\ ~([F1 EXCEPT ![{}] = 2] \in S)
          /\ [F1 EXCEPT ![{}] = 1] \in S
====
