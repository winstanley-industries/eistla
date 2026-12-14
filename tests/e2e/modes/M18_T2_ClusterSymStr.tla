---- MODULE M18_T2_ClusterSymStr ----
EXTENDS Naturals, TLC

CONSTANT Peers

VARIABLE owner, step, label

Sym == Permutations(Peers)

Init ==
    /\ owner \in Peers
    /\ step = 0
    /\ label = ToString(0)

Next ==
    /\ owner' \in Peers
    /\ step' = (step + 1) % 4
    /\ label' = ToString((step + 1) % 4)

Inv ==
    /\ owner \in Peers
    /\ step \in 0..3
    /\ label = ToString(step)
====
