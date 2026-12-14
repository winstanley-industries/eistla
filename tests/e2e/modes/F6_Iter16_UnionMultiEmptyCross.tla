---- MODULE F6_Iter16_UnionMultiEmptyCross ----
EXTENDS Naturals, FiniteSets
VARIABLE x

Init == x = 0
Next == x < 1 /\ x' = x + 1

Inv ==
    /\ Cardinality(({} \X Nat) \cup ({} \X STRING)) = 0
    /\ Cardinality([(({} \X Nat) \cup ({} \X STRING)) -> {1, 2}]) = 1
    /\ [n \in (({} \X Nat) \cup ({} \X STRING)) |-> 1] = <<>>
    /\ (({} \X Nat) \cup ({} \X STRING)) = {}
    /\ [n \in (({} \X Nat) \cup (1..2)) |-> n] = <<1, 2>>
====
