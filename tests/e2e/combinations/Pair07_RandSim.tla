---- MODULE Pair07_RandSim ----
EXTENDS Naturals, Randomization

VARIABLE chosen, round

Pool == {1, 2, 3, 4}

Init ==
    /\ chosen = RandomSubset(2, Pool)
    /\ round = 0

Next ==
    /\ round < 4
    /\ chosen' = RandomSubset(2, Pool)
    /\ round' = round + 1

Inv ==
    /\ chosen \subseteq Pool
    /\ round \in 0..4

====
