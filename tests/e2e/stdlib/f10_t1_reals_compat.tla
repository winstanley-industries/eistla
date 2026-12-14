---- MODULE f10_t1_reals_compat ----
EXTENDS Reals

VARIABLE x

Init == x = 0

Next ==
    IF x < 2
    THEN x' = x + 1
    ELSE UNCHANGED x

Inv ==
    /\ x \in Nat
    /\ x \in Int
    /\ ((x + 3) * 2 - 1) \div 2 >= 0
    /\ (x % 2) \in {0, 1}
    /\ (-x) <= 0
====
