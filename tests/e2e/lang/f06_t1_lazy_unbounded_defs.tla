---- MODULE f06_t1_lazy_unbounded_defs ----
EXTENDS Naturals

UnusedChoose == CHOOSE v : TRUE
UnusedForall == \A v : v = v
UnusedExists == \E v : v = 1
UnusedLet == LET u == CHOOSE v : v = 0 IN u

VARIABLE x

Init == x \in {0, 1}

Next == x' = x

Inv == x \in {0, 1}
====
