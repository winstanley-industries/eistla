---- MODULE f05_t1_nondec_literals ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ (\b1010 = 10)
    /\ (\B1010 = 10)
    /\ (\o17 = 15)
    /\ (\O17 = 15)
    /\ (\h1f = 31)
    /\ (\H1F = 31)
====
