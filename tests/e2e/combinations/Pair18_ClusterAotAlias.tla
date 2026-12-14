---- MODULE Pair18_ClusterAotAlias ----
EXTENDS Naturals

VARIABLE ticket, steady

Init ==
    /\ ticket = 0
    /\ steady = 42

Next ==
    /\ ticket < 4
    /\ ticket' = ticket + 1
    /\ steady' = steady

Inv == ticket < 3

AliasSummary ==
    [
        ticket |-> ticket,
        steady |-> steady,
        summary |-> ticket * 10
    ]

====
