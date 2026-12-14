---- MODULE M21RandomizationAndToolbox ----
EXTENDS Randomization, Toolbox, Naturals, FiniteSets, Sequences

VARIABLE x

DummyTrace == <<[x |-> 0], [x |-> 1]>>

ASSUME
    /\ RandomSetOfSubsets(1, 0, {1, 2}) = {{}}
    /\ Len(TestRandomSetOfSubsets(3, 1, {1, 2})) = 5

Init ==
    /\ x = 0
    /\ _TEPosition = 1
    /\ Cardinality(RandomSubset(3, 1..10000)) = 3
    /\ RandomSubset(3, 1..10000) \subseteq (1..10000)
    /\ RandomSetOfSubsets(2, 3, 1..8) \subseteq SUBSET (1..8)

Next ==
    /\ x < 2
    /\ x' = x + 1
    /\ _TEPosition = 2

Inv ==
    /\ x \in 0..2
    /\ _TETrace = DummyTrace
    /\ _TEPosition <= 2

====
