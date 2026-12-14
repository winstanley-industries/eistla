---- MODULE f10_t1_reals_eval ----
EXTENDS Reals

VARIABLE x

Init == x = 1.5

Next == UNCHANGED x

Inv ==
    /\ (1 / 2) + (1 / 2) = 1
    /\ 1.5 = (3 / 2)
    /\ 0 / 5 = 0
    /\ (1 / 2) \in Real
    /\ 1.5 \in Real
    /\ Infinity \notin Real
    /\ \A r \in {0, 1, 1 / 2, 1.5} : r < Infinity
    /\ -Infinity < 0
====
