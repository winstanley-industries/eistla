---- MODULE F6_Iter15_UnionEmptyCrossFuncAndSubset ----
EXTENDS Naturals, FiniteSets, TLC
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

Inv ==
    LET D == {s \in (1..5000000) \cup ({} \X Nat) : s = 1}
    IN /\ [k \in (({} \X Nat) \cup (1..3)) |-> k] = <<1, 2, 3>>
       /\ [k \in ((1..3) \cup ({} \X Nat)) |-> k] = <<1, 2, 3>>
       /\ [({} \X Nat) -> {1, 2}] = {<<>>}
       /\ [D -> {1, 2}] = {1 :> 1, 1 :> 2}
       /\ Cardinality([D -> {1, 2}]) = 2
       /\ SUBSET D = {{}, {1}}
       /\ Cardinality(SUBSET D) = 2
       /\ x \in 0..1
====
