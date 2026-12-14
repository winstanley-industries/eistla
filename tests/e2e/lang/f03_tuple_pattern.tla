---- MODULE f03_tuple_pattern ----
EXTENDS Naturals

VARIABLE v

pairF[<<a, b>> \in (1..2) \X (3..4)] == a + b

Init == v = 0

Next == v' = 1 - v

Inv ==
  LET lp[<<p, q>> \in {<<2, 5>>}] == p * q
  IN /\ pairF[<<1, 3>>] = 4
     /\ pairF[<<2, 4>>] = 6
     /\ lp[<<2, 5>>] = 10
====
