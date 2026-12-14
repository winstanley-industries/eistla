---- MODULE f10_t2_randomization_boundaries ----
EXTENDS Randomization, Naturals, FiniteSets

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ RandomSubset(0, 1..3) = {}
    /\ RandomSubset(0, {}) = {}
    /\ RandomSubset(3, 1..3) = 1..3
    /\ RandomSubset(5, 1..3) = 1..3
    /\ RandomSetOfSubsets(0, 1, {1, 2}) = {}
====
