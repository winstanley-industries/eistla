---- MODULE F6_Iter15_FuncEqSetPredExcept ----
EXTENDS Naturals, FiniteSets, TLC
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

D1 == {n \in 1..5000000 : n = 1}
D2 == {n \in 1..5000000 : n \in 1..2}

Inv ==
    LET F1 == [[n \in D1 |-> 1] EXCEPT ![1] = 2]
        F2 == [n \in D1 |-> 2]
        G1 == [[[n \in D2 |-> 1] EXCEPT ![1] = 2] EXCEPT ![2] = 3]
        G2 == [[n \in D2 |-> 9] EXCEPT ![1] = 2, ![2] = 3]
        GPart == [[n \in D2 |-> 1] EXCEPT ![1] = 2]
    IN /\ F1 = F2
       /\ F2 = F1
       /\ {F1} = {F2}
       /\ Cardinality({F1, F2}) = 1
       /\ F1 = (1 :> 2)
       /\ G1 = G2
       /\ {G1} = {G2}
       /\ Cardinality({G1, G2}) = 1
       /\ ~(GPart = [n \in D2 |-> 2])
       /\ x \in 0..1
====
