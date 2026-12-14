---- MODULE f09_t2_any_nested_membership ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ {} \in Any
    /\ <<>> \in Any
    /\ Any \in Any
    /\ [k \in {} |-> k] \in [{} -> Any]
    /\ (1 :> "x") \in [{1} -> Any]
    /\ ~((1 :> "x") \in [{} -> Any])
    /\ {1, 2} \in SUBSET Any
====
