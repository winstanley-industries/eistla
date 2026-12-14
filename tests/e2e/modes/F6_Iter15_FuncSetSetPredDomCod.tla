---- MODULE F6_Iter15_FuncSetSetPredDomCod ----
EXTENDS Naturals, FiniteSets
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

D == {n \in 1..5000000 : n = 1}
C == {n \in 1..5000000 : n <= 2}

Inv ==
    LET S == {f \in [D -> C] : f[1] = 1}
    IN /\ Cardinality([D -> {1, 2}]) = 2
       /\ Cardinality([D -> C]) = 2
       /\ S = {[s \in {1} |-> 1]}
       /\ SUBSET D = {{}, {1}}
       /\ x \in 0..1
====
