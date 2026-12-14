---- MODULE f03_tuple_arity_mismatch ----
EXTENDS Naturals

VARIABLE v

pairF[<<a, b>> \in (1..2) \X (3..4)] == a + b

Init == v = pairF[1, 3]

Next == v' = v
====
