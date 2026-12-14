---- MODULE F6_Iter16_OversizedLazyFuncVar ----
EXTENDS Naturals
VARIABLES f, x

Init ==
    /\ f = [p \in (1..5000000) \X {1} |-> 1]
    /\ x = 0

Next ==
    /\ x' = x + 1
    /\ f' = f

Inv == x < 2
====
