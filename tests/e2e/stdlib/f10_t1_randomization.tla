---- MODULE f10_t1_randomization ----
EXTENDS Randomization, Naturals, FiniteSets, Sequences

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    LET sub == RandomSubset(2, 1..4)
        subs == RandomSetOfSubsets(3, 2, 1..4)
        counts == TestRandomSetOfSubsets(3, 2, 1..4)
    IN /\ sub \subseteq (1..4)
       /\ Cardinality(sub) = 2
       /\ subs \subseteq SUBSET (1..4)
       /\ Cardinality(subs) <= 3
       /\ Len(counts) = 5
====
