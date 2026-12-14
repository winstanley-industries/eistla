---- MODULE M221Combinatorics ----
EXTENDS Naturals, Combinatorics

VARIABLE step

Init == step = 0
Next == step < 2 /\ step' = step + 1

Inv ==
    /\ factorial[0] = 1
    /\ factorial[5] = 120
    /\ choose(5, 2) = 10
    /\ choose(12, 6) = 924
    /\ step \in 0..2
====
