---- MODULE f09_t1_any_membership ----
EXTENDS TLC, Naturals

VARIABLE x, f

Init ==
    /\ x = 0
    /\ f = [i \in 1..2 |-> IF i = 1 THEN 42 ELSE "hi"]

Next ==
    \/ (x = 0 /\ x' = 1 /\ f' = [i \in 1..2 |-> IF i = 1 THEN {1, 2} ELSE <<3, 4>>])
    \/ (x = 1 /\ x' = 2 /\ f' = [i \in 1..2 |-> [a |-> i]])
    \/ (x = 2 /\ UNCHANGED <<x, f>>)

Inv ==
    /\ x \in Any
    /\ f \in Any
    /\ f \in [1..2 -> Any]
    /\ <<1, "a">> \in Any
    /\ [k |-> 7] \in Any
====
